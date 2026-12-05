use super::*;

impl<'a, 'b> FnLower<'a, 'b> {
    pub(super) fn lower_expr_fresh(
        &mut self,
        expr: &Expr,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<Value, String> {
        match &expr.kind {
            ExprKind::Int(n) => Ok(self.builder.ins().iconst(types::I64, *n)),
            ExprKind::Float(x) => Ok(self.builder.ins().iconst(types::I64, x.to_bits() as i64)),
            ExprKind::Bool(b) => Ok(self
                .builder
                .ins()
                .iconst(types::I64, if *b { 1 } else { 0 })),
            ExprKind::Str(s) => {
                let boxed: Box<[u8]> = s.as_bytes().to_vec().into_boxed_slice();
                let ptr = boxed.as_ptr() as i64;
                let len = boxed.len() as i64;
                self.interned_strings.push(boxed);
                Ok(self.call_rt_2(self.rt.text_new, ptr, len))
            }
            ExprKind::RecordLit { name, fields, .. } => {
                let layout = self
                    .records
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("unknown record `{}` in codegen", name))?;
                if let Some(c_lay) = &layout.c_layout {
                    let sz_v = self.builder.ins().iconst(types::I64, c_lay.size as i64);
                    let obj = self.call_rt_1(self.rt.cstruct_alloc, sz_v);
                    let base = self.call_rt_1(self.rt.cstruct_data_ptr, obj);
                    self.temp_rc_scopes.push(vec![obj]);
                    for (fname, fexpr) in fields {
                        if let Some(cfl) = c_lay.fields.iter().find(|f| f.name == *fname) {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(fexpr, &mut temps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok(v);
                            }
                            self.emit_mem_store(base, cfl.byte_offset as i32, v, &cfl.ty, false)?;
                            self.flush_temps(&temps);
                        }
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                let obj = if !layout.rc_mask_words.is_empty() {
                    let bm_ptr = self.intern_overflow_rc_mask(&layout.rc_mask_words);
                    let tv = self.builder.ins().iconst(types::I64, layout.tag);
                    let lv = self.builder.ins().iconst(types::I64, layout.fields.len() as i64);
                    let bv = self.builder.ins().iconst(types::I64, bm_ptr);
                    self.call_rt_3(self.rt.rc_alloc_overflow, tv, lv, bv)
                } else {
                    let o = self.call_rt_2(self.rt.rc_alloc, layout.tag, layout.fields.len() as i64);
                    if layout.rc_mask != 0 {
                        let mv = self.builder.ins().iconst(types::I64, layout.rc_mask);
                        self.call_rt_2_void(self.rt.rc_set_rc_mask, o, mv);
                    }
                    o
                };
                self.temp_rc_scopes.push(vec![obj]);
                for (fname, fexpr) in fields {
                    if let Some((idx, fl)) = layout
                        .fields
                        .iter()
                        .enumerate()
                        .find(|(_, f)| f.name == *fname)
                    {
                        let val = if fl.is_rc {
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
                            return Ok(val);
                        }
                        self.call_rt_3_void(self.rt.rc_set_field, obj, idx as i64, val);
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
                        return Ok(val);
                    }
                    let total_bytes = (alen * stride) as i64;
                    let sz_v = self.builder.ins().iconst(types::I64, total_bytes);
                    let obj = self.call_rt_1(self.rt.cstruct_alloc, sz_v);
                    let base = self.call_rt_1(self.rt.cstruct_data_ptr, obj);
                    if alen <= 16 {
                        for idx in 0..alen {
                            self.emit_mem_store(base, (idx * stride) as i32, val, &elem_ty, false)?;
                        }
                    } else {
                        let ivar = self.builder.declare_var(types::I64);
                        let z0 = self.builder.ins().iconst(types::I64, 0);
                        self.builder.def_var(ivar, z0);
                        let hdr = self.builder.create_block();
                        let body = self.builder.create_block();
                        let done = self.builder.create_block();
                        self.builder.ins().jump(hdr, &[]);
                        self.builder.switch_to_block(hdr);
                        let cur = self.builder.use_var(ivar);
                        let lim = self.builder.ins().iconst(types::I64, alen as i64);
                        let cond = self.builder.ins().icmp(IntCC::SignedLessThan, cur, lim);
                        self.builder.ins().brif(cond, body, &[], done, &[]);
                        self.builder.switch_to_block(body);
                        self.builder.seal_block(body);
                        let sv = self.builder.ins().iconst(types::I64, stride as i64);
                        let boff = self.builder.ins().imul(cur, sv);
                        let eptr = self.builder.ins().iadd(base, boff);
                        self.emit_mem_store(eptr, 0, val, &elem_ty, false)?;
                        let one = self.builder.ins().iconst(types::I64, 1);
                        let nxt = self.builder.ins().iadd(cur, one);
                        self.builder.def_var(ivar, nxt);
                        self.builder.ins().jump(hdr, &[]);
                        self.builder.seal_block(hdr);
                        self.builder.switch_to_block(done);
                        self.builder.seal_block(done);
                    }
                    self.flush_temps(&temps);
                    return Ok(obj);
                }
                let mut temps = Vec::new();
                let init_v = self.lower_expr_borrowed(value, &mut temps)?;
                if self.terminated {
                    return Ok(init_v);
                }
                let cnt_v = self.builder.ins().iconst(types::I64, alen as i64);
                let rc_flag = self.builder.ins().iconst(types::I64, 1);
                let fref = self.module.declare_func_in_func(self.rt.list_filled, self.builder.func);
                let call = self.builder.ins().call(fref, &[cnt_v, init_v, rc_flag]);
                let res = self.builder.inst_results(call)[0];
                self.flush_temps(&temps);
                Ok(res)
            }
            ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
                if let ExprKind::Float(x) = &inner.kind {
                    if is_f32_type_expr(ty, self.alias_bases) {
                        return Ok(self.builder.ins().iconst(types::I64, (*x as f32).to_bits() as i64));
                    }
                }
                let src_ty = self.infer_expr_type(inner);
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(inner, &mut temps)?;
                if self.terminated {
                    return Ok(v);
                }
                self.flush_temps(&temps);
                Ok(self.emit_cast(v, &src_ty, ty))
            }
            ExprKind::List(elems) => {
                if let Some(exp) = expected_ty {
                    if let Some((elem_ty, alen, stride, false)) = self.array_layout(exp) {
                        let total_bytes = (alen * stride) as i64;
                        let sz_v = self.builder.ins().iconst(types::I64, total_bytes);
                        let obj = self.call_rt_1(self.rt.cstruct_alloc, sz_v);
                        let base = self.call_rt_1(self.rt.cstruct_data_ptr, obj);
                        self.temp_rc_scopes.push(vec![obj]);
                        for (idx, e) in elems.iter().enumerate() {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(e, &mut temps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok(v);
                            }
                            self.emit_mem_store(base, (idx * stride) as i32, v, &elem_ty, false)?;
                            self.flush_temps(&temps);
                        }
                        self.temp_rc_scopes.pop();
                        return Ok(obj);
                    }
                }
                let exp_elem_ty = expected_ty.and_then(|t| self.list_elem_ty(t));
                let elem_is_rc = exp_elem_ty
                    .as_ref()
                    .is_some_and(|et| self.type_is_rc(et))
                    || elems.iter().any(|e| self.expr_produces_rc(e));
                let obj = self.call_rt_2(self.rt.rc_alloc, TAG_LIST, elems.len() as i64);
                if elem_is_rc {
                    let mv = self.builder.ins().iconst(types::I64, RC_MASK_ALL as i64);
                    self.call_rt_2_void(self.rt.rc_set_rc_mask, obj, mv);
                }
                self.temp_rc_scopes.push(vec![obj]);
                for (idx, e) in elems.iter().enumerate() {
                    let val = if elem_is_rc {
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
                        return Ok(val);
                    }
                    self.call_rt_3_void(self.rt.rc_set_field, obj, idx as i64, val);
                }
                self.temp_rc_scopes.pop();
                Ok(obj)
            }
            ExprKind::Tuple(elems) => {
                let exp_elems = expected_ty.and_then(|t| match resolve_alias_ty(t, self.alias_bases) {
                    TypeExpr::Tuple(es, _) => Some(es),
                    _ => None,
                });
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
                let obj = if rc_indices.iter().any(|&i| i >= 64) {
                    let num_words = elems.len().div_ceil(64).max(1);
                    let mut words = vec![0u64; num_words];
                    for idx in rc_indices {
                        words[idx >> 6] |= 1u64 << (idx & 63);
                    }
                    let boxed: Box<[u64]> = words.into_boxed_slice();
                    let bm_ptr = boxed.as_ptr() as usize as i64;
                    self.overflow_rc_masks.push(boxed);
                    let tv = self.builder.ins().iconst(types::I64, TAG_TUPLE);
                    let lv = self.builder.ins().iconst(types::I64, elems.len() as i64);
                    let bv = self.builder.ins().iconst(types::I64, bm_ptr);
                    self.call_rt_3(self.rt.rc_alloc_overflow, tv, lv, bv)
                } else {
                    let o = self.call_rt_2(self.rt.rc_alloc, TAG_TUPLE, elems.len() as i64);
                    if rc_mask != 0 {
                        let mv = self.builder.ins().iconst(types::I64, rc_mask as i64);
                        self.call_rt_2_void(self.rt.rc_set_rc_mask, o, mv);
                    }
                    o
                };
                self.temp_rc_scopes.push(vec![obj]);
                for (idx, e) in elems.iter().enumerate() {
                    let ety = exp_elems.as_ref().and_then(|es| es.get(idx));
                    let is_rc = ety.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(e);
                    let val = if is_rc {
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
                        return Ok(val);
                    }
                    self.call_rt_3_void(self.rt.rc_set_field, obj, idx as i64, val);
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
                    return Ok(v);
                }
                self.flush_temps(&temps);
                match op {
                    UnOp::Neg => {
                        if matches!(sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                            let mask = self.builder.ins().iconst(types::I64, 0x8000);
                            Ok(self.builder.ins().bxor(v, mask))
                        } else if sk == Some(ScalarKind::F32) {
                            let i32v = self.builder.ins().ireduce(types::I32, v);
                            let fv = self.builder.ins().bitcast(types::F32, MemFlags::new(), i32v);
                            let neg = self.builder.ins().fneg(fv);
                            let o32 = self.builder.ins().bitcast(types::I32, MemFlags::new(), neg);
                            Ok(self.builder.ins().uextend(types::I64, o32))
                        } else if is_flt {
                            let fv = self.builder.ins().bitcast(types::F64, MemFlags::new(), v);
                            let neg = self.builder.ins().fneg(fv);
                            Ok(self.builder.ins().bitcast(types::I64, MemFlags::new(), neg))
                        } else {
                            let neg = self.builder.ins().ineg(v);
                            Ok(if let Some(k) = sk { self.normalize_scalar(neg, k) } else { neg })
                        }
                    }
                    UnOp::BitNot => {
                        let inv = self.builder.ins().bnot(v);
                        Ok(if let Some(k) = sk { self.normalize_scalar(inv, k) } else { inv })
                    }
                    UnOp::Not => {
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let eq = self.builder.ins().icmp(IntCC::Equal, v, zero);
                        Ok(self.builder.ins().uextend(types::I64, eq))
                    }
                }
            }
            ExprKind::Binary {
                op: BinOp::And,
                left,
                right,
            } => {
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let z = self.builder.ins().iconst(types::I64, 0);
                let lb = self.builder.ins().icmp(IntCC::NotEqual, l, z);
                let rhs_b = self.builder.create_block();
                let short_b = self.builder.create_block();
                let merge_b = self.builder.create_block();
                self.builder.append_block_param(merge_b, types::I64);
                self.builder.ins().brif(lb, rhs_b, &[], short_b, &[]);

                self.builder.switch_to_block(short_b);
                self.builder.seal_block(short_b);
                let fval = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().jump(merge_b, &[fval.into()]);

                self.builder.switch_to_block(rhs_b);
                self.builder.seal_block(rhs_b);
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rz = self.builder.ins().iconst(types::I64, 0);
                    let rb = self.builder.ins().icmp(IntCC::NotEqual, r, rz);
                    let rval = self.builder.ins().uextend(types::I64, rb);
                    self.builder.ins().jump(merge_b, &[rval.into()]);
                }
                // `merge_b` is always reachable via `short_b`!
                self.terminated = false;
                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                Ok(self.builder.block_params(merge_b)[0])
            }
            ExprKind::Binary {
                op: BinOp::Or,
                left,
                right,
            } => {
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let z = self.builder.ins().iconst(types::I64, 0);
                let lb = self.builder.ins().icmp(IntCC::NotEqual, l, z);
                let short_b = self.builder.create_block();
                let rhs_b = self.builder.create_block();
                let merge_b = self.builder.create_block();
                self.builder.append_block_param(merge_b, types::I64);
                self.builder.ins().brif(lb, short_b, &[], rhs_b, &[]);

                self.builder.switch_to_block(short_b);
                self.builder.seal_block(short_b);
                let tval = self.builder.ins().iconst(types::I64, 1);
                self.builder.ins().jump(merge_b, &[tval.into()]);

                self.builder.switch_to_block(rhs_b);
                self.builder.seal_block(rhs_b);
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rz = self.builder.ins().iconst(types::I64, 0);
                    let rb = self.builder.ins().icmp(IntCC::NotEqual, r, rz);
                    let rval = self.builder.ins().uextend(types::I64, rb);
                    self.builder.ins().jump(merge_b, &[rval.into()]);
                }
                // `merge_b` is always reachable via `short_b`!
                self.terminated = false;
                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                Ok(self.builder.block_params(merge_b)[0])
            }
            ExprKind::Binary {
                op: BinOp::Implies,
                left,
                right,
            } => {
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let z = self.builder.ins().iconst(types::I64, 0);
                let lb = self.builder.ins().icmp(IntCC::NotEqual, l, z);
                let rhs_b = self.builder.create_block();
                let short_b = self.builder.create_block();
                let merge_b = self.builder.create_block();
                self.builder.append_block_param(merge_b, types::I64);
                // `left => right`: if `left` is true evaluate `right`; if `left` is false short-circuit to `true` (1).
                self.builder.ins().brif(lb, rhs_b, &[], short_b, &[]);

                self.builder.switch_to_block(short_b);
                self.builder.seal_block(short_b);
                let tval = self.builder.ins().iconst(types::I64, 1);
                self.builder.ins().jump(merge_b, &[tval.into()]);

                self.builder.switch_to_block(rhs_b);
                self.builder.seal_block(rhs_b);
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rz = self.builder.ins().iconst(types::I64, 0);
                    let rb = self.builder.ins().icmp(IntCC::NotEqual, r, rz);
                    let rval = self.builder.ins().uextend(types::I64, rb);
                    self.builder.ins().jump(merge_b, &[rval.into()]);
                }
                self.terminated = false;
                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                Ok(self.builder.block_params(merge_b)[0])
            }
            ExprKind::Binary { op, left, right } => {
                let text_cmp = self.is_text_expr(left) || self.is_text_expr(right);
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
                    return Ok(l);
                }
                self.temp_rc_scopes.push(ltemps);
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                let mut temps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok(r);
                }
                temps.extend(rtemps);
                if *op == BinOp::Concat {
                    let res = self.call_rt_2_vals(self.rt.str_concat, l, r);
                    self.flush_temps(&temps);
                    return Ok(res);
                }
                if text_cmp && matches!(op, BinOp::Eq | BinOp::Ne) {
                    let eq = self.call_rt_2_vals(self.rt.text_eq, l, r);
                    self.flush_temps(&temps);
                    if *op == BinOp::Eq {
                        return Ok(eq);
                    }
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let ne = self.builder.ins().icmp(IntCC::Equal, eq, zero);
                    return Ok(self.builder.ins().uextend(types::I64, ne));
                }
                self.flush_temps(&temps);
                if matches!(eff_sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                    let (to_f64, from_f64) = if eff_sk == Some(ScalarKind::F16) {
                        (self.rt.f16_to_f64, self.rt.f64_to_f16)
                    } else {
                        (self.rt.bf16_to_f64, self.rt.f64_to_bf16)
                    };
                    let l64 = self.call_rt_1(to_f64, l);
                    let r64 = self.call_rt_1(to_f64, r);
                    let lf = self.builder.ins().bitcast(types::F64, MemFlags::new(), l64);
                    let rf = self.builder.ins().bitcast(types::F64, MemFlags::new(), r64);
                    let v = match op {
                        BinOp::Add => {
                            let fv = self.builder.ins().fadd(lf, rf);
                            let b64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), fv);
                            self.call_rt_1(from_f64, b64)
                        }
                        BinOp::Sub => {
                            let fv = self.builder.ins().fsub(lf, rf);
                            let b64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), fv);
                            self.call_rt_1(from_f64, b64)
                        }
                        BinOp::Mul => {
                            let fv = self.builder.ins().fmul(lf, rf);
                            let b64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), fv);
                            self.call_rt_1(from_f64, b64)
                        }
                        BinOp::Div => {
                            let fv = self.builder.ins().fdiv(lf, rf);
                            let b64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), fv);
                            self.call_rt_1(from_f64, b64)
                        }
                        BinOp::Eq => {
                            let c = self.builder.ins().fcmp(FloatCC::Equal, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Ne => {
                            let c = self.builder.ins().fcmp(FloatCC::NotEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Lt => {
                            let c = self.builder.ins().fcmp(FloatCC::LessThan, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Le => {
                            let c = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Gt => {
                            let c = self.builder.ins().fcmp(FloatCC::GreaterThan, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Ge => {
                            let c = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        other => return Err(format!("unsupported float16/bfloat16 op {:?} in codegen", other)),
                    };
                    return Ok(v);
                }
                if eff_sk == Some(ScalarKind::F32) {
                    let l32 = self.builder.ins().ireduce(types::I32, l);
                    let r32 = self.builder.ins().ireduce(types::I32, r);
                    let lf = self.builder.ins().bitcast(types::F32, MemFlags::new(), l32);
                    let rf = self.builder.ins().bitcast(types::F32, MemFlags::new(), r32);
                    let v = match op {
                        BinOp::Add => {
                            let fv = self.builder.ins().fadd(lf, rf);
                            let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), fv);
                            self.builder.ins().uextend(types::I64, i32v)
                        }
                        BinOp::Sub => {
                            let fv = self.builder.ins().fsub(lf, rf);
                            let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), fv);
                            self.builder.ins().uextend(types::I64, i32v)
                        }
                        BinOp::Mul => {
                            let fv = self.builder.ins().fmul(lf, rf);
                            let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), fv);
                            self.builder.ins().uextend(types::I64, i32v)
                        }
                        BinOp::Div => {
                            let fv = self.builder.ins().fdiv(lf, rf);
                            let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), fv);
                            self.builder.ins().uextend(types::I64, i32v)
                        }
                        BinOp::Eq => {
                            let c = self.builder.ins().fcmp(FloatCC::Equal, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Ne => {
                            let c = self.builder.ins().fcmp(FloatCC::NotEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Lt => {
                            let c = self.builder.ins().fcmp(FloatCC::LessThan, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Le => {
                            let c = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Gt => {
                            let c = self.builder.ins().fcmp(FloatCC::GreaterThan, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Ge => {
                            let c = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        other => return Err(format!("unsupported float32 op {:?} in codegen", other)),
                    };
                    return Ok(v);
                }
                if float_op {
                    let lf = self.builder.ins().bitcast(types::F64, MemFlags::new(), l);
                    let rf = self.builder.ins().bitcast(types::F64, MemFlags::new(), r);
                    let v = match op {
                        BinOp::Add => {
                            let fv = self.builder.ins().fadd(lf, rf);
                            self.builder.ins().bitcast(types::I64, MemFlags::new(), fv)
                        }
                        BinOp::Sub => {
                            let fv = self.builder.ins().fsub(lf, rf);
                            self.builder.ins().bitcast(types::I64, MemFlags::new(), fv)
                        }
                        BinOp::Mul => {
                            let fv = self.builder.ins().fmul(lf, rf);
                            self.builder.ins().bitcast(types::I64, MemFlags::new(), fv)
                        }
                        BinOp::Div => {
                            let fv = self.builder.ins().fdiv(lf, rf);
                            self.builder.ins().bitcast(types::I64, MemFlags::new(), fv)
                        }
                        BinOp::Eq => {
                            let c = self.builder.ins().fcmp(FloatCC::Equal, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Ne => {
                            let c = self.builder.ins().fcmp(FloatCC::NotEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Lt => {
                            let c = self.builder.ins().fcmp(FloatCC::LessThan, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Le => {
                            let c = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Gt => {
                            let c = self.builder.ins().fcmp(FloatCC::GreaterThan, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        BinOp::Ge => {
                            let c = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, lf, rf);
                            self.builder.ins().uextend(types::I64, c)
                        }
                        other => return Err(format!("unsupported float op {:?} in codegen", other)),
                    };
                    return Ok(v);
                }
                let is_unsigned = eff_sk.is_some_and(|k| k.is_unsigned());
                let is_signed_narrow = matches!(eff_sk, Some(ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32));
                let is_cmp = matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                );
                let v = match op {
                    BinOp::Add => self.builder.ins().iadd(l, r),
                    BinOp::Sub => self.builder.ins().isub(l, r),
                    BinOp::Mul => self.builder.ins().imul(l, r),
                    BinOp::Div => {
                        if is_unsigned {
                            self.builder.ins().udiv(l, r)
                        } else {
                            self.builder.ins().sdiv(l, r)
                        }
                    }
                    BinOp::Mod => {
                        if is_unsigned {
                            self.builder.ins().urem(l, r)
                        } else {
                            self.builder.ins().srem(l, r)
                        }
                    }
                    BinOp::BitAnd => self.builder.ins().band(l, r),
                    BinOp::BitOr => self.builder.ins().bor(l, r),
                    BinOp::BitXor => self.builder.ins().bxor(l, r),
                    BinOp::Shl => self.builder.ins().ishl(l, r),
                    BinOp::Shr => {
                        if is_signed_narrow {
                            self.builder.ins().sshr(l, r)
                        } else {
                            self.builder.ins().ushr(l, r)
                        }
                    }
                    BinOp::Eq => {
                        let c = self.builder.ins().icmp(IntCC::Equal, l, r);
                        self.builder.ins().uextend(types::I64, c)
                    }
                    BinOp::Ne => {
                        let c = self.builder.ins().icmp(IntCC::NotEqual, l, r);
                        self.builder.ins().uextend(types::I64, c)
                    }
                    BinOp::Lt => {
                        let cc = if is_unsigned { IntCC::UnsignedLessThan } else { IntCC::SignedLessThan };
                        let c = self.builder.ins().icmp(cc, l, r);
                        self.builder.ins().uextend(types::I64, c)
                    }
                    BinOp::Le => {
                        let cc = if is_unsigned { IntCC::UnsignedLessThanOrEqual } else { IntCC::SignedLessThanOrEqual };
                        let c = self.builder.ins().icmp(cc, l, r);
                        self.builder.ins().uextend(types::I64, c)
                    }
                    BinOp::Gt => {
                        let cc = if is_unsigned { IntCC::UnsignedGreaterThan } else { IntCC::SignedGreaterThan };
                        let c = self.builder.ins().icmp(cc, l, r);
                        self.builder.ins().uextend(types::I64, c)
                    }
                    BinOp::Ge => {
                        let cc = if is_unsigned { IntCC::UnsignedGreaterThanOrEqual } else { IntCC::SignedGreaterThanOrEqual };
                        let c = self.builder.ins().icmp(cc, l, r);
                        self.builder.ins().uextend(types::I64, c)
                    }
                    other => return Err(format!("unsupported binary op {:?} in codegen", other)),
                };
                if !is_cmp {
                    if let Some(k) = eff_sk {
                        return Ok(self.normalize_scalar(v, k));
                    }
                }
                Ok(v)
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Field { target, field } if field == "parse" => {
                    if let ExprKind::Ident(rname) = &target.kind {
                        let pname = format!("{}__parse", rname);
                        let fid = *self.func_ids.get(&pname).ok_or_else(|| {
                            format!("no derived parser `{}.parse` found", rname)
                        })?;
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut arg_vals = Vec::new();
                        for a in args {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok(av);
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            arg_vals.push(av);
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();
                        let local_callee = self.module.declare_func_in_func(fid, self.builder.func);
                        let call = self.builder.ins().call(local_callee, &arg_vals);
                        let ret = self.builder.inst_results(call)[0];
                        self.flush_temps(&temps);
                        return Ok(ret);
                    }
                    Err("unsupported `.parse()` target".into())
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
                                format!("unknown method `{}` on `dyn {}` in Cranelift codegen", field, interface)
                            })?;
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut dtemps = Vec::new();
                        let mut d_val = self.lower_expr_borrowed(target, &mut dtemps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok(d_val);
                        }
                        self.temp_rc_scopes[tscope].extend(dtemps);
                        let mut call_args = Vec::new();
                        let mut inout_dyn_slot: Option<(Value, cranelift_codegen::ir::StackSlot)> = None;

                        if dm.is_inout_self {
                            let d_uniq = self.call_rt_1(self.rt.rc_ensure_unique, d_val);
                            if let ExprKind::Ident(vname) = &target.kind {
                                if let Some(&var) = self.vars.get(vname) {
                                    if self.inout_vars.contains(vname) {
                                        let slot_ptr = self.builder.use_var(var);
                                        self.builder.ins().store(MemFlags::new(), d_uniq, slot_ptr, 0);
                                    } else {
                                        self.builder.def_var(var, d_uniq);
                                    }
                                }
                            }
                            d_val = d_uniq;
                            let z0 = self.builder.ins().iconst(types::I64, 0);
                            let data_val = self.call_rt_2_vals(self.rt.rc_get_field, d_val, z0);
                            let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                                StackSlotKind::ExplicitSlot,
                                8,
                                3,
                            ));
                            self.builder.ins().stack_store(data_val, ss, 0);
                            let addr = self.builder.ins().stack_addr(types::I64, ss, 0);
                            call_args.push(addr);
                            inout_dyn_slot = Some((d_uniq, ss));
                        } else {
                            let z0 = self.builder.ins().iconst(types::I64, 0);
                            let data_val = self.call_rt_2_vals(self.rt.rc_get_field, d_val, z0);
                            call_args.push(data_val);
                        }

                        let mut inout_writebacks: Vec<(String, cranelift_codegen::ir::StackSlot)> =
                            Vec::new();
                        let mut inout_field_writebacks: Vec<(
                            Value,
                            usize,
                            cranelift_codegen::ir::StackSlot,
                        )> = Vec::new();
                        for (idx, a) in args.iter().enumerate() {
                            let is_inout = dm.params_inout.get(idx).copied().unwrap_or(false);
                            if is_inout {
                                match &a.value.kind {
                                    ExprKind::Ident(vname) => {
                                        let cur_val = self.load_ident_val(vname)?;
                                        let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                                            StackSlotKind::ExplicitSlot,
                                            8,
                                            3,
                                        ));
                                        self.builder.ins().stack_store(cur_val, ss, 0);
                                        let addr = self.builder.ins().stack_addr(types::I64, ss, 0);
                                        call_args.push(addr);
                                        inout_writebacks.push((vname.clone(), ss));
                                    }
                                    ExprKind::Field { target: obj, field }
                                        if matches!(&obj.kind, ExprKind::Ident(_)) =>
                                    {
                                        let ExprKind::Ident(vname) = &obj.kind else {
                                            unreachable!()
                                        };
                                        let (fidx, _) = self.resolve_field_layout(obj, field)?;
                                        let cur_obj = self.load_ident_val(vname)?;
                                        let uniq_obj = self.call_rt_1(self.rt.rc_ensure_unique, cur_obj);
                                        let var = self.vars[vname];
                                        if self.inout_vars.contains(vname) {
                                            let slot_ptr = self.builder.use_var(var);
                                            self.builder.ins().store(MemFlags::new(), uniq_obj, slot_ptr, 0);
                                        } else {
                                            self.builder.def_var(var, uniq_obj);
                                        }
                                        let idx_v = self.builder.ins().iconst(types::I64, fidx as i64);
                                        let cur_fv = self.call_rt_2_vals(self.rt.rc_get_field, uniq_obj, idx_v);
                                        let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                                            StackSlotKind::ExplicitSlot,
                                            8,
                                            3,
                                        ));
                                        self.builder.ins().stack_store(cur_fv, ss, 0);
                                        let addr = self.builder.ins().stack_addr(types::I64, ss, 0);
                                        call_args.push(addr);
                                        inout_field_writebacks.push((uniq_obj, fidx, ss));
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
                                    return Ok(av);
                                }
                                self.temp_rc_scopes[tscope].extend(atemps);
                                call_args.push(av);
                            }
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();

                        let one = self.builder.ins().iconst(types::I64, 1);
                        let vt_ptr = self.call_rt_2_vals(self.rt.rc_get_field, d_val, one);
                        let fn_ptr = self.builder.ins().load(
                            types::I64,
                            MemFlags::new(),
                            vt_ptr,
                            (dm.slot_idx * 8) as i32,
                        );
                        let mut sig = self.module.make_signature();
                        for _ in 0..call_args.len() {
                            sig.params.push(AbiParam::new(types::I64));
                        }
                        sig.returns.push(AbiParam::new(types::I64));
                        let sig_ref = self.builder.import_signature(sig);
                        let call = self.builder.ins().call_indirect(sig_ref, fn_ptr, &call_args);
                        let ret = self.builder.inst_results(call)[0];

                        if let Some((d_uniq, ss)) = inout_dyn_slot {
                            let updated = self.builder.ins().stack_load(types::I64, ss, 0);
                            self.call_rt_3_void(self.rt.rc_set_field_raw, d_uniq, 0, updated);
                        }
                        self.flush_temps(&temps);
                        for (vname, ss) in inout_writebacks {
                            let updated = self.builder.ins().stack_load(types::I64, ss, 0);
                            let var = self.vars[&vname];
                            if self.inout_vars.contains(&vname) {
                                let slot_ptr = self.builder.use_var(var);
                                self.builder
                                    .ins()
                                    .store(MemFlags::new(), updated, slot_ptr, 0);
                            } else {
                                self.builder.def_var(var, updated);
                            }
                        }
                        for (uniq_obj, fidx, ss) in inout_field_writebacks {
                            let updated = self.builder.ins().stack_load(types::I64, ss, 0);
                            self.call_rt_3_void(self.rt.rc_set_field_raw, uniq_obj, fidx as i64, updated);
                        }
                        self.emit_check_host_error_abort(ret, dm.returns_rc);
                        return Ok(ret);
                    }
                    Err(format!(
                        "unsupported method call `{}` on `{}` in codegen",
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
                        let obj = self.call_rt_2(self.rt.rc_alloc, TAG_CLOSURE, (1 + captures.len()) as i64);
                        if rc_mask != 0 {
                            let mv = self.builder.ins().iconst(types::I64, rc_mask);
                            self.call_rt_2_void(self.rt.rc_set_rc_mask, obj, mv);
                        }
                        let fid = *self
                            .func_ids
                            .get(&csym)
                            .ok_or_else(|| format!("missing closure fn `{}`", csym))?;
                        let fref = self.module.declare_func_in_func(fid, self.builder.func);
                        let fptr = self.builder.ins().func_addr(types::I64, fref);
                        self.call_rt_3_void(self.rt.rc_set_field, obj, 0, fptr);
                        self.temp_rc_scopes.push(vec![obj]);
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
                                return Ok(cv);
                            }
                            self.call_rt_3_void(self.rt.rc_set_field, obj, (k + 1) as i64, cv);
                        }
                        self.temp_rc_scopes.pop();
                        return Ok(obj);
                    }
                    if fname == "__closure_get" && args.len() == 2 {
                        let mut etemps = Vec::new();
                        let env = self.lower_expr_borrowed(&args[0].value, &mut etemps)?;
                        if self.terminated {
                            return Ok(env);
                        }
                        self.temp_rc_scopes.push(etemps);
                        let mut itemps = Vec::new();
                        let idx = self.lower_expr_borrowed(&args[1].value, &mut itemps)?;
                        let etemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok(idx);
                        }
                        let res = self.call_rt_2_vals(self.rt.rc_get_field, env, idx);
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
                            return Ok(cl_val);
                        }
                        self.temp_rc_scopes[tscope].extend(ctemps);
                        let mut call_args = Vec::with_capacity(args.len());
                        call_args.push(cl_val);
                        for a in &args[1..] {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok(av);
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            call_args.push(av);
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();
                        let z0 = self.builder.ins().iconst(types::I64, 0);
                        let fn_ptr = self.call_rt_2_vals(self.rt.rc_get_field, cl_val, z0);
                        let mut sig = self.module.make_signature();
                        for _ in 0..call_args.len() {
                            sig.params.push(AbiParam::new(types::I64));
                        }
                        sig.returns.push(AbiParam::new(types::I64));
                        let sig_ref = self.builder.import_signature(sig);
                        let call = self.builder.ins().call_indirect(sig_ref, fn_ptr, &call_args);
                        let ret = self.builder.inst_results(call)[0];
                        self.flush_temps(&temps);
                        let ret_is_rc = expected_ty.is_some_and(|t| self.type_is_rc(t))
                            || self.expr_produces_rc(expr);
                        self.emit_check_host_error_abort(ret, ret_is_rc);
                        return Ok(ret);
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
                            return Ok(data_val);
                        }
                        let obj = self.call_rt_2(self.rt.rc_alloc, TAG_DYN, 2);
                        if data_is_rc {
                            let mv = self.builder.ins().iconst(types::I64, 1);
                            self.call_rt_2_void(self.rt.rc_set_rc_mask, obj, mv);
                        }
                        self.call_rt_3_void(self.rt.rc_set_field, obj, 0, data_val);
                        let did = *self
                            .vtable_data_ids
                            .get(&vsym)
                            .ok_or_else(|| format!("missing vtable data `{}`", vsym))?;
                        let gv = self.module.declare_data_in_func(did, self.builder.func);
                        let vt_ptr = self.builder.ins().global_value(types::I64, gv);
                        self.call_rt_3_void(self.rt.rc_set_field, obj, 1, vt_ptr);
                        return Ok(obj);
                    }
                    if fname == "len" && args.len() == 1 {
                        let arg_ty = self.infer_expr_type(&args[0].value);
                        if let Some((_, alen, _, _)) = self.array_layout(&arg_ty) {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                            if self.terminated {
                                return Ok(v);
                            }
                            self.flush_temps(&temps);
                            return Ok(self.builder.ins().iconst(types::I64, alen as i64));
                        }
                        if matches!(resolve_alias_ty(&arg_ty, self.alias_bases), TypeExpr::Named { ref name, .. } if name == "BytesSlice") {
                            let fid = self.func_ids["slice_len"];
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                            if self.terminated {
                                return Ok(v);
                            }
                            let res = self.call_rt_1(fid, v);
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(v);
                        }
                        let res = self.call_rt_1(self.rt.rc_get_len, v);
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if is_consuming_cow_builtin(fname) && !args.is_empty() {
                        let fid = *self
                            .func_ids
                            .get(fname)
                            .ok_or_else(|| format!("unknown cow builtin `{}`", fname))?;
                        let mut call_args = Vec::with_capacity(args.len());
                        let a0 = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok(a0);
                        }
                        call_args.push(a0);
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(vec![a0]);
                        for a in &args[1..] {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok(av);
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            call_args.push(av);
                        }
                        let mut all_temps = self.temp_rc_scopes.pop().unwrap();
                        all_temps.remove(0); // `a0` is consumed by the COW builtin
                        let fref = self.module.declare_func_in_func(fid, self.builder.func);
                        let call = self.builder.ins().call(fref, &call_args);
                        let ret = self.builder.inst_results(call)[0];
                        self.flush_temps(&all_temps);
                        return Ok(ret);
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
                            return Ok(a);
                        }
                        self.temp_rc_scopes.push(atemps);
                        let mut btemps = Vec::new();
                        let b = self.lower_expr_borrowed(&args[1].value, &mut btemps)?;
                        let atemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok(b);
                        }
                        self.flush_temps(&btemps);
                        self.flush_temps(&atemps);
                        let out = match fname.as_str() {
                            "wrapping_add" => {
                                let r = self.builder.ins().iadd(a, b);
                                self.normalize_scalar(r, sk)
                            }
                            "wrapping_sub" => {
                                let r = self.builder.ins().isub(a, b);
                                self.normalize_scalar(r, sk)
                            }
                            "wrapping_mul" => {
                                let r = self.builder.ins().imul(a, b);
                                self.normalize_scalar(r, sk)
                            }
                            "saturating_add" => {
                                if sk.is_unsigned() {
                                    let max_u = self.builder.ins().iconst(types::I64, sk.max_i128().unwrap_or(u64::MAX as i128) as u64 as i64);
                                    let sum = self.builder.ins().iadd(a, b);
                                    if matches!(sk, ScalarKind::U64) {
                                        let ovf = self.builder.ins().icmp(IntCC::UnsignedLessThan, sum, a);
                                        self.builder.ins().select(ovf, max_u, sum)
                                    } else {
                                        let ovf = self.builder.ins().icmp(IntCC::UnsignedGreaterThan, sum, max_u);
                                        self.builder.ins().select(ovf, max_u, sum)
                                    }
                                } else {
                                    let lo = sk.min_i128().unwrap_or(i64::MIN as i128) as i64;
                                    let hi = sk.max_i128().unwrap_or(i64::MAX as i128) as i64;
                                    let min_v = self.builder.ins().iconst(types::I64, lo);
                                    let max_v = self.builder.ins().iconst(types::I64, hi);
                                    let sum = self.builder.ins().iadd(a, b);
                                    if matches!(sk, ScalarKind::I64) {
                                        let z = self.builder.ins().iconst(types::I64, 0);
                                        let b_pos = self.builder.ins().icmp(IntCC::SignedGreaterThan, b, z);
                                        let b_neg = self.builder.ins().icmp(IntCC::SignedLessThan, b, z);
                                        let pos_ovf = self.builder.ins().icmp(IntCC::SignedLessThan, sum, a);
                                        let neg_ovf = self.builder.ins().icmp(IntCC::SignedGreaterThan, sum, a);
                                        let is_hi = self.builder.ins().band(b_pos, pos_ovf);
                                        let is_lo = self.builder.ins().band(b_neg, neg_ovf);
                                        let s1 = self.builder.ins().select(is_hi, max_v, sum);
                                        self.builder.ins().select(is_lo, min_v, s1)
                                    } else {
                                        let too_hi = self.builder.ins().icmp(IntCC::SignedGreaterThan, sum, max_v);
                                        let too_lo = self.builder.ins().icmp(IntCC::SignedLessThan, sum, min_v);
                                        let s1 = self.builder.ins().select(too_hi, max_v, sum);
                                        self.builder.ins().select(too_lo, min_v, s1)
                                    }
                                }
                            }
                            _ => {
                                // saturating_sub
                                if sk.is_unsigned() {
                                    let z = self.builder.ins().iconst(types::I64, 0);
                                    let under = self.builder.ins().icmp(IntCC::UnsignedLessThan, a, b);
                                    let diff = self.builder.ins().isub(a, b);
                                    self.builder.ins().select(under, z, diff)
                                } else {
                                    let lo = sk.min_i128().unwrap_or(i64::MIN as i128) as i64;
                                    let hi = sk.max_i128().unwrap_or(i64::MAX as i128) as i64;
                                    let min_v = self.builder.ins().iconst(types::I64, lo);
                                    let max_v = self.builder.ins().iconst(types::I64, hi);
                                    let diff = self.builder.ins().isub(a, b);
                                    if matches!(sk, ScalarKind::I64) {
                                        let z = self.builder.ins().iconst(types::I64, 0);
                                        let b_neg = self.builder.ins().icmp(IntCC::SignedLessThan, b, z);
                                        let b_pos = self.builder.ins().icmp(IntCC::SignedGreaterThan, b, z);
                                        let pos_ovf = self.builder.ins().icmp(IntCC::SignedLessThan, diff, a);
                                        let neg_ovf = self.builder.ins().icmp(IntCC::SignedGreaterThan, diff, a);
                                        let is_hi = self.builder.ins().band(b_neg, pos_ovf);
                                        let is_lo = self.builder.ins().band(b_pos, neg_ovf);
                                        let s1 = self.builder.ins().select(is_hi, max_v, diff);
                                        self.builder.ins().select(is_lo, min_v, s1)
                                    } else {
                                        let too_hi = self.builder.ins().icmp(IntCC::SignedGreaterThan, diff, max_v);
                                        let too_lo = self.builder.ins().icmp(IntCC::SignedLessThan, diff, min_v);
                                        let s1 = self.builder.ins().select(too_hi, max_v, diff);
                                        self.builder.ins().select(too_lo, min_v, s1)
                                    }
                                }
                            }
                        };
                        return Ok(out);
                    }
                    if fname == "null_ptr" && args.is_empty() {
                        return Ok(self.builder.ins().iconst(types::I64, 0));
                    }
                    if fname == "ptr_is_null" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(p);
                        }
                        self.flush_temps(&temps);
                        let z = self.builder.ins().iconst(types::I64, 0);
                        let eq = self.builder.ins().icmp(IntCC::Equal, p, z);
                        return Ok(self.builder.ins().uextend(types::I64, eq));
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
                                    let uniq = self.call_rt_1(self.rt.rc_ensure_unique, cur);
                                    let var = self.vars[vname];
                                    if self.inout_vars.contains(vname) {
                                        let slot_ptr = self.builder.use_var(var);
                                        self.builder.ins().store(MemFlags::new(), uniq, slot_ptr, 0);
                                    } else {
                                        self.builder.def_var(var, uniq);
                                    }
                                    return Ok(self.call_rt_1(self.rt.cstruct_data_ptr, uniq));
                                }
                            }
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(arg, &mut temps)?;
                            if self.terminated {
                                return Ok(v);
                            }
                            let p = self.call_rt_1(self.rt.cstruct_data_ptr, v);
                            self.flush_temps(&temps);
                            return Ok(p);
                        }
                        if let ExprKind::Ident(vname) = &arg.kind {
                            if self.inout_vars.contains(vname) {
                                let var = self.vars[vname];
                                return Ok(self.builder.use_var(var));
                            }
                        }
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(arg, &mut temps)?;
                        if self.terminated {
                            return Ok(v);
                        }
                        let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                            StackSlotKind::ExplicitSlot,
                            8,
                            3,
                        ));
                        let addr = self.builder.ins().stack_addr(types::I64, ss, 0);
                        self.emit_mem_store(addr, 0, v, &abase, false)?;
                        self.flush_temps(&temps);
                        return Ok(addr);
                    }
                    if fname == "__ptr_add" && args.len() == 3 {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut t0 = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut t0)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok(p);
                        }
                        self.temp_rc_scopes[tscope].extend(t0);
                        let mut t1 = Vec::new();
                        let n = self.lower_expr_borrowed(&args[1].value, &mut t1)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok(n);
                        }
                        self.temp_rc_scopes[tscope].extend(t1);
                        let mut t2 = Vec::new();
                        let sz = self.lower_expr_borrowed(&args[2].value, &mut t2)?;
                        let mut temps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok(sz);
                        }
                        temps.extend(t2);
                        self.flush_temps(&temps);
                        let off = self.builder.ins().imul(n, sz);
                        return Ok(self.builder.ins().iadd(p, off));
                    }
                    if (fname == "ptr_read" || fname == "volatile_read") && args.len() == 1 {
                        let pty = self.infer_expr_type(&args[0].value);
                        let elem_ty = self
                            .ptr_pointee_ty(&pty)
                            .unwrap_or_else(|| named_ty("Int64"));
                        let mut temps = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(p);
                        }
                        let v = self.emit_mem_load(p, 0, &elem_ty, fname == "volatile_read")?;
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
                            return Ok(p);
                        }
                        self.temp_rc_scopes.push(ptemps);
                        let mut vtemps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[1].value, &mut vtemps)?;
                        let ptemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok(v);
                        }
                        self.emit_mem_store(p, 0, v, &elem_ty, fname == "volatile_write")?;
                        self.flush_temps(&vtemps);
                        self.flush_temps(&ptemps);
                        return Ok(self.builder.ins().iconst(types::I64, 0));
                    }
                    if fname == "c_fn_ptr" && args.len() == 1 {
                        if let ExprKind::Ident(target) = &args[0].value.kind {
                            let ccb_fid = *self.c_callback_ids.get(target).ok_or_else(|| {
                                format!("`c_fn_ptr({})` target trampoline not generated", target)
                            })?;
                            let fref = self.module.declare_func_in_func(ccb_fid, self.builder.func);
                            return Ok(self.builder.ins().func_addr(types::I64, fref));
                        }
                        return Err("`c_fn_ptr` requires a top-level function identifier".into());
                    }
                    if let Some(ef) = self.extern_fns.get(fname).cloned() {
                        let fid = *self.extern_func_ids.get(fname).ok_or_else(|| {
                            format!(
                                "unresolved extern \"C\" symbol `{}` in JIT (use `taut build --c-src ...` or `-l ...` to link external C code)",
                                fname
                            )
                        })?;
                        return self.emit_extern_c_call(&ef, fid, args);
                    }
                    if fname == "push" && args.len() == 2 {
                        let xs_ty = self.infer_expr_type(&args[0].value);
                        let elem_is_rc = self
                            .list_elem_ty(&xs_ty)
                            .is_some_and(|et| self.type_is_rc(&et))
                            || self.expr_produces_rc(&args[1].value);
                        // Non-consuming `push`: own `xs` (inc if ident so `taut_list_push` COW-clones!)
                        let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok(xs);
                        }
                        self.temp_rc_scopes.push(vec![xs]);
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
                            return Ok(val);
                        }
                        if elem_is_rc {
                            let mv = self.builder.ins().iconst(types::I64, RC_MASK_ALL as i64);
                            self.call_rt_2_void(self.rt.rc_set_rc_mask, xs, mv);
                        }
                        return Ok(self.call_rt_2_vals(self.rt.list_push, xs, val));
                    }
                    if fname == "list_filled" && args.len() == 2 {
                        let elem_is_rc = expected_ty
                            .and_then(|t| self.list_elem_ty(t))
                            .is_some_and(|et| self.type_is_rc(&et))
                            || self.type_is_rc(&self.infer_expr_type(&args[1].value))
                            || self.expr_produces_rc(&args[1].value);
                        let mut ctemps = Vec::new();
                        let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                        if self.terminated {
                            return Ok(count_v);
                        }
                        self.temp_rc_scopes.push(ctemps);
                        let mut itemps = Vec::new();
                        let init_v = self.lower_expr_borrowed(&args[1].value, &mut itemps)?;
                        let ctemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok(init_v);
                        }
                        let rc_flag = self
                            .builder
                            .ins()
                            .iconst(types::I64, if elem_is_rc { 1 } else { 0 });
                        let fref = self
                            .module
                            .declare_func_in_func(self.rt.list_filled, self.builder.func);
                        let call = self.builder.ins().call(fref, &[count_v, init_v, rc_flag]);
                        let res = self.builder.inst_results(call)[0];
                        self.flush_temps(&itemps);
                        self.flush_temps(&ctemps);
                        return Ok(res);
                    }
                    if fname == "list_pop_shrink" && args.len() == 1 {
                        let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok(xs);
                        }
                        return Ok(self.call_rt_1(self.rt.list_pop_shrink, xs));
                    }
                    if fname == "__rc_tag" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(v);
                        }
                        let tag = self.call_rt_1(self.rt.rc_get_tag, v);
                        self.flush_temps(&temps);
                        return Ok(tag);
                    }
                    if fname == "panic" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let msg = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(msg);
                        }
                        let file_s = self.source_file_for_span(expr.span).to_string();
                        let fptr = self.intern_cstr_ptr(&file_s);
                        let line_v = self.builder.ins().iconst(types::I64, expr.span.line as i64);
                        let ret = self.call_rt_3(self.rt.rt_panic, msg, fptr, line_v);
                        self.flush_temps(&temps);
                        self.emit_check_host_error_abort(ret, false);
                        return Ok(ret);
                    }
                    if fname == "yield_val" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(v);
                        }
                        self.flush_temps(&temps);
                        return Ok(self.call_rt_1(self.rt.async_yield_create, v));
                    }
                    if fname == "block_on" && args.len() == 1 {
                        let fut = self.lower_expr_owned(&args[0].value, None)?;
                        if self.terminated {
                            return Ok(fut);
                        }
                        let res = self.call_rt_1(self.rt.async_block_on, fut);
                        let ret_is_rc = expected_ty.is_some_and(|t| self.type_is_rc(t))
                            || self.expr_produces_rc(expr);
                        self.emit_check_host_error_abort(res, ret_is_rc);
                        return Ok(res);
                    }
                    if fname == "async_task" && args.len() == 1 {
                        return self.lower_expr_owned(&args[0].value, None);
                    }
                    if fname == "future_poll" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(fut);
                        }
                        let ready = self.call_rt_1(self.rt.async_poll_frame, fut);
                        self.flush_temps(&temps);
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let b = self.builder.ins().icmp(IntCC::NotEqual, ready, zero);
                        let out = self.builder.ins().uextend(types::I64, b);
                        self.emit_check_host_error_abort(out, false);
                        return Ok(out);
                    }
                    if fname == "future_result" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(fut);
                        }
                        let res = self.call_rt_1(self.rt.async_take_result, fut);
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "future_wait_hint" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok(fut);
                        }
                        let hint = self.call_rt_1(self.rt.async_wait_hint, fut);
                        self.flush_temps(&temps);
                        return Ok(hint);
                    }
                    if let Some(v) = self.try_emit_simd_jit_builtin(fname, args)? {
                        return Ok(v);
                    }
                    if let Some(&tag) = self.enum_tags.get(fname) {
                        if !self.func_ids.contains_key(fname) {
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

                    let fid = *self
                        .func_ids
                        .get(fname)
                        .ok_or_else(|| format!("unknown function `{}` in codegen", fname))?;
                    let meta = self.fn_metas.get(fname).cloned();
                    let tscope = self.temp_rc_scopes.len();
                    self.temp_rc_scopes.push(Vec::new());
                    let mut arg_vals = Vec::new();
                    let mut inout_writebacks: Vec<(String, cranelift_codegen::ir::StackSlot)> =
                        Vec::new();
                    let mut inout_field_writebacks: Vec<(Value, usize, cranelift_codegen::ir::StackSlot)> =
                        Vec::new();

                    for (idx, a) in args.iter().enumerate() {
                        let is_inout = meta
                            .as_ref()
                            .and_then(|m| m.params_inout.get(idx).copied())
                            .unwrap_or(false);
                        let pty = meta.as_ref().and_then(|m| m.param_tys.get(idx));
                        if is_inout {
                            match &a.value.kind {
                                ExprKind::Ident(vname) => {
                                    let cur_val = self.load_ident_val(vname)?;
                                    let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                                        StackSlotKind::ExplicitSlot,
                                        8,
                                        3,
                                    ));
                                    self.builder.ins().stack_store(cur_val, ss, 0);
                                    let addr = self.builder.ins().stack_addr(types::I64, ss, 0);
                                    arg_vals.push(addr);
                                    inout_writebacks.push((vname.clone(), ss));
                                }
                                ExprKind::Field { target: obj, field }
                                    if matches!(&obj.kind, ExprKind::Ident(_)) =>
                                {
                                    let ExprKind::Ident(vname) = &obj.kind else {
                                        unreachable!()
                                    };
                                    let (fidx, _) = self.resolve_field_layout(obj, field)?;
                                    let cur_obj = self.load_ident_val(vname)?;
                                    let uniq_obj = self.call_rt_1(self.rt.rc_ensure_unique, cur_obj);
                                    let var = self.vars[vname];
                                    if self.inout_vars.contains(vname) {
                                        let slot_ptr = self.builder.use_var(var);
                                        self.builder.ins().store(MemFlags::new(), uniq_obj, slot_ptr, 0);
                                    } else {
                                        self.builder.def_var(var, uniq_obj);
                                    }
                                    let idx_v = self.builder.ins().iconst(types::I64, fidx as i64);
                                    let cur_fv = self.call_rt_2_vals(self.rt.rc_get_field, uniq_obj, idx_v);
                                    let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                                        StackSlotKind::ExplicitSlot,
                                        8,
                                        3,
                                    ));
                                    self.builder.ins().stack_store(cur_fv, ss, 0);
                                    let addr = self.builder.ins().stack_addr(types::I64, ss, 0);
                                    arg_vals.push(addr);
                                    inout_field_writebacks.push((uniq_obj, fidx, ss));
                                }
                                _ => {
                                    self.temp_rc_scopes.pop();
                                    return Err(format!(
                                        "`inout` argument {} of `{}` must be a variable or record field",
                                        idx, fname
                                    ));
                                }
                            }
                        } else if matches!(&a.value.kind, ExprKind::List(es) if es.is_empty())
                            && pty.is_some()
                        {
                            let lv = self.lower_expr_owned(&a.value, pty)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok(lv);
                            }
                            self.temp_rc_scopes[tscope].push(lv);
                            arg_vals.push(lv);
                        } else {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok(av);
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            arg_vals.push(av);
                        }
                    }
                    let temps = self.temp_rc_scopes.pop().unwrap();
                    let local_callee = self.module.declare_func_in_func(fid, self.builder.func);
                    let call = self.builder.ins().call(local_callee, &arg_vals);
                    let ret = self.builder.inst_results(call)[0];
                    self.flush_temps(&temps);

                    for (vname, ss) in inout_writebacks {
                        let updated = self.builder.ins().stack_load(types::I64, ss, 0);
                        let var = self.vars[&vname];
                        if self.inout_vars.contains(&vname) {
                            let slot_ptr = self.builder.use_var(var);
                            self.builder
                                .ins()
                                .store(MemFlags::new(), updated, slot_ptr, 0);
                        } else {
                            self.builder.def_var(var, updated);
                        }
                    }
                    for (uniq_obj, fidx, ss) in inout_field_writebacks {
                        let updated = self.builder.ins().stack_load(types::I64, ss, 0);
                        self.call_rt_3_void(self.rt.rc_set_field_raw, uniq_obj, fidx as i64, updated);
                    }
                    let may_trigger_host_error = matches!(
                        fname.as_str(),
                        "tg_host_unsupported"
                            | "thread_join"
                            | "task_join"
                            | "chan_recv"
                            | "mutex_lock"
                            | "thread_sleep_ms"
                            | "task_yield"
                    ) || !CORE_SYSCALLS.iter().any(|s| s.taut_name == fname.as_str());
                    if may_trigger_host_error {
                        let ret_is_rc = meta.as_ref().is_some_and(|m| m.returns_rc)
                            || CORE_SYSCALLS
                                .iter()
                                .find(|s| s.taut_name == fname.as_str())
                                .is_some_and(|s| s.returns_rc);
                        self.emit_check_host_error_abort(ret, ret_is_rc);
                    }
                    Ok(ret)
                }
                _ => Err("unsupported indirect call in codegen".into()),
            },
            _ => Ok(self.builder.ins().iconst(types::I64, 0)),
        }
    }

    pub(super) fn lower_enum_ctor(
        &mut self,
        tag: i64,
        payload_tys: &[TypeExpr],
        args: &[CallArg],
    ) -> Result<Value, String> {
        let mut rc_mask = 0u64;
        let mut rc_indices: Vec<usize> = Vec::new();
        for (idx, a) in args.iter().enumerate() {
            let pty = payload_tys.get(idx);
            let is_rc = pty.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(&a.value);
            if is_rc {
                rc_indices.push(idx);
                if idx < 64 {
                    rc_mask |= 1u64 << idx;
                }
            }
        }
        let obj = if rc_indices.iter().any(|&i| i >= 64) {
            let num_words = args.len().div_ceil(64).max(1);
            let mut words = vec![0u64; num_words];
            for idx in rc_indices {
                words[idx >> 6] |= 1u64 << (idx & 63);
            }
            let boxed: Box<[u64]> = words.into_boxed_slice();
            let bm_ptr = boxed.as_ptr() as usize as i64;
            self.overflow_rc_masks.push(boxed);
            let tv = self.builder.ins().iconst(types::I64, tag);
            let lv = self.builder.ins().iconst(types::I64, args.len() as i64);
            let bv = self.builder.ins().iconst(types::I64, bm_ptr);
            self.call_rt_3(self.rt.rc_alloc_overflow, tv, lv, bv)
        } else {
            let o = self.call_rt_2(self.rt.rc_alloc, tag, args.len() as i64);
            if rc_mask != 0 {
                let mv = self.builder.ins().iconst(types::I64, rc_mask as i64);
                self.call_rt_2_void(self.rt.rc_set_rc_mask, o, mv);
            }
            o
        };
        self.temp_rc_scopes.push(vec![obj]);
        for (idx, a) in args.iter().enumerate() {
            let pty = payload_tys.get(idx);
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
                return Ok(av);
            }
            self.call_rt_3_void(self.rt.rc_set_field, obj, idx as i64, av);
        }
        self.temp_rc_scopes.pop();
        Ok(obj)
    }

    /// Emits native Cranelift vector SIMD IR (`types::I8X16`, `types::F32X4`) directly in JIT
    /// without FFI calls or intermediate heap boxing for hot SwissTable/JSON/vector primitives.
    fn try_emit_simd_jit_builtin(
        &mut self,
        fname: &str,
        args: &[CallArg],
    ) -> Result<Option<Value>, String> {
        if !fname.starts_with("simd_") {
            return Ok(None);
        }
        match fname {
            "simd_bytes_cmpeq_mask16" | "simd_bytes_cmplt_mask16" | "simd_bytes_cmpgt_mask16"
                if args.len() == 3 =>
            {
                let mut temps = Vec::new();
                let buf = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                if self.terminated {
                    return Ok(Some(buf));
                }
                let tscope = self.temp_rc_scopes.len();
                self.temp_rc_scopes.push(temps);
                let mut t1 = Vec::new();
                let off = self.lower_expr_borrowed(&args[1].value, &mut t1)?;
                if self.terminated {
                    self.temp_rc_scopes.pop();
                    return Ok(Some(off));
                }
                self.temp_rc_scopes[tscope].extend(t1);
                let mut t2 = Vec::new();
                let tgt = self.lower_expr_borrowed(&args[2].value, &mut t2)?;
                let mut all_temps = self.temp_rc_scopes.pop().unwrap();
                all_temps.extend(t2);
                if self.terminated {
                    return Ok(Some(tgt));
                }

                let cc = match fname {
                    "simd_bytes_cmpeq_mask16" => IntCC::Equal,
                    "simd_bytes_cmplt_mask16" => IntCC::UnsignedLessThan,
                    _ => IntCC::UnsignedGreaterThan,
                };
                let chk_b = self.builder.create_block();
                let ok_b = self.builder.create_block();
                let oob_b = self.builder.create_block();
                let end_b = self.builder.create_block();
                self.builder.append_block_param(end_b, types::I64);

                let zero = self.builder.ins().iconst(types::I64, 0);
                let nz = self.builder.ins().icmp(IntCC::NotEqual, buf, zero);
                let ge0 = self.builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, off, zero);
                let pre = self.builder.ins().band(nz, ge0);
                self.builder.ins().brif(pre, chk_b, &[], oob_b, &[]);

                self.builder.switch_to_block(chk_b);
                self.builder.seal_block(chk_b);
                let len_v = self.builder.ins().load(types::I64, MemFlags::new(), buf, 16);
                let end_off = self.builder.ins().iadd_imm(off, 16);
                let in_b = self.builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, end_off, len_v);
                self.builder.ins().brif(in_b, ok_b, &[], oob_b, &[]);

                self.builder.switch_to_block(ok_b);
                self.builder.seal_block(ok_b);
                let data_p = self.builder.ins().iadd_imm(buf, 40);
                let ep = self.builder.ins().iadd(data_p, off);
                let vec = self.builder.ins().load(types::I8X16, MemFlags::new(), ep, 0);
                let t8 = self.builder.ins().ireduce(types::I8, tgt);
                let splat = self.builder.ins().splat(types::I8X16, t8);
                let cmp = self.builder.ins().icmp(cc, vec, splat);
                let m16 = self.builder.ins().vhigh_bits(types::I16, cmp);
                let m64 = self.builder.ins().uextend(types::I64, m16);
                self.builder.ins().jump(end_b, &[m64.into()]);

                self.builder.switch_to_block(oob_b);
                self.builder.seal_block(oob_b);
                let z0 = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().jump(end_b, &[z0.into()]);

                self.builder.switch_to_block(end_b);
                self.builder.seal_block(end_b);
                let out = self.builder.block_params(end_b)[0];
                self.flush_temps(&all_temps);
                Ok(Some(out))
            }
            "simd_u8x16_cmpeq_mask" | "simd_u8x16_cmplt_mask" if args.len() == 2 => {
                let mut temps = Vec::new();
                let vh = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                if self.terminated {
                    return Ok(Some(vh));
                }
                self.temp_rc_scopes.push(temps);
                let mut t1 = Vec::new();
                let tgt = self.lower_expr_borrowed(&args[1].value, &mut t1)?;
                let mut all_temps = self.temp_rc_scopes.pop().unwrap();
                all_temps.extend(t1);
                if self.terminated {
                    return Ok(Some(tgt));
                }

                let cc = if fname == "simd_u8x16_cmpeq_mask" {
                    IntCC::Equal
                } else {
                    IntCC::UnsignedLessThan
                };
                let ok_b = self.builder.create_block();
                let oob_b = self.builder.create_block();
                let end_b = self.builder.create_block();
                self.builder.append_block_param(end_b, types::I64);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let nz = self.builder.ins().icmp(IntCC::NotEqual, vh, zero);
                self.builder.ins().brif(nz, ok_b, &[], oob_b, &[]);

                self.builder.switch_to_block(ok_b);
                self.builder.seal_block(ok_b);
                let vec = self.builder.ins().load(types::I8X16, MemFlags::new(), vh, 40);
                let t8 = self.builder.ins().ireduce(types::I8, tgt);
                let splat = self.builder.ins().splat(types::I8X16, t8);
                let cmp = self.builder.ins().icmp(cc, vec, splat);
                let m16 = self.builder.ins().vhigh_bits(types::I16, cmp);
                let m64 = self.builder.ins().uextend(types::I64, m16);
                self.builder.ins().jump(end_b, &[m64.into()]);

                self.builder.switch_to_block(oob_b);
                self.builder.seal_block(oob_b);
                let z0 = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().jump(end_b, &[z0.into()]);

                self.builder.switch_to_block(end_b);
                self.builder.seal_block(end_b);
                let out = self.builder.block_params(end_b)[0];
                self.flush_temps(&all_temps);
                Ok(Some(out))
            }
            "simd_u8x16_cmpeq_vec_mask" if args.len() == 2 => {
                let mut temps = Vec::new();
                let ah = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                if self.terminated {
                    return Ok(Some(ah));
                }
                self.temp_rc_scopes.push(temps);
                let mut t1 = Vec::new();
                let bh = self.lower_expr_borrowed(&args[1].value, &mut t1)?;
                let mut all_temps = self.temp_rc_scopes.pop().unwrap();
                all_temps.extend(t1);
                if self.terminated {
                    return Ok(Some(bh));
                }

                let ok_b = self.builder.create_block();
                let oob_b = self.builder.create_block();
                let end_b = self.builder.create_block();
                self.builder.append_block_param(end_b, types::I64);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let anz = self.builder.ins().icmp(IntCC::NotEqual, ah, zero);
                let bnz = self.builder.ins().icmp(IntCC::NotEqual, bh, zero);
                let both = self.builder.ins().band(anz, bnz);
                self.builder.ins().brif(both, ok_b, &[], oob_b, &[]);

                self.builder.switch_to_block(ok_b);
                self.builder.seal_block(ok_b);
                let va = self.builder.ins().load(types::I8X16, MemFlags::new(), ah, 40);
                let vb = self.builder.ins().load(types::I8X16, MemFlags::new(), bh, 40);
                let cmp = self.builder.ins().icmp(IntCC::Equal, va, vb);
                let m16 = self.builder.ins().vhigh_bits(types::I16, cmp);
                let m64 = self.builder.ins().uextend(types::I64, m16);
                self.builder.ins().jump(end_b, &[m64.into()]);

                self.builder.switch_to_block(oob_b);
                self.builder.seal_block(oob_b);
                let z0 = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().jump(end_b, &[z0.into()]);

                self.builder.switch_to_block(end_b);
                self.builder.seal_block(end_b);
                let out = self.builder.block_params(end_b)[0];
                self.flush_temps(&all_temps);
                Ok(Some(out))
            }
            "simd_f32x4_dot" if args.len() == 2 => {
                let mut temps = Vec::new();
                let ah = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                if self.terminated {
                    return Ok(Some(ah));
                }
                self.temp_rc_scopes.push(temps);
                let mut t1 = Vec::new();
                let bh = self.lower_expr_borrowed(&args[1].value, &mut t1)?;
                let mut all_temps = self.temp_rc_scopes.pop().unwrap();
                all_temps.extend(t1);
                if self.terminated {
                    return Ok(Some(bh));
                }

                let ok_b = self.builder.create_block();
                let oob_b = self.builder.create_block();
                let end_b = self.builder.create_block();
                self.builder.append_block_param(end_b, types::I64);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let anz = self.builder.ins().icmp(IntCC::NotEqual, ah, zero);
                let bnz = self.builder.ins().icmp(IntCC::NotEqual, bh, zero);
                let both = self.builder.ins().band(anz, bnz);
                self.builder.ins().brif(both, ok_b, &[], oob_b, &[]);

                self.builder.switch_to_block(ok_b);
                self.builder.seal_block(ok_b);
                let va = self.builder.ins().load(types::F32X4, MemFlags::new(), ah, 40);
                let vb = self.builder.ins().load(types::F32X4, MemFlags::new(), bh, 40);
                let prod = self.builder.ins().fmul(va, vb);
                let l0 = self.builder.ins().extractlane(prod, 0);
                let l1 = self.builder.ins().extractlane(prod, 1);
                let l2 = self.builder.ins().extractlane(prod, 2);
                let l3 = self.builder.ins().extractlane(prod, 3);
                let s01 = self.builder.ins().fadd(l0, l1);
                let s23 = self.builder.ins().fadd(l2, l3);
                let sum = self.builder.ins().fadd(s01, s23);
                let bits = self.builder.ins().bitcast(types::I32, MemFlags::new(), sum);
                let out64 = self.builder.ins().uextend(types::I64, bits);
                self.builder.ins().jump(end_b, &[out64.into()]);

                self.builder.switch_to_block(oob_b);
                self.builder.seal_block(oob_b);
                let z0 = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().jump(end_b, &[z0.into()]);

                self.builder.switch_to_block(end_b);
                self.builder.seal_block(end_b);
                let out = self.builder.block_params(end_b)[0];
                self.flush_temps(&all_temps);
                Ok(Some(out))
            }
            "simd_f32x4_reduce_sum" if args.len() == 1 => {
                let mut temps = Vec::new();
                let vh = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                if self.terminated {
                    return Ok(Some(vh));
                }
                let ok_b = self.builder.create_block();
                let oob_b = self.builder.create_block();
                let end_b = self.builder.create_block();
                self.builder.append_block_param(end_b, types::I64);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let nz = self.builder.ins().icmp(IntCC::NotEqual, vh, zero);
                self.builder.ins().brif(nz, ok_b, &[], oob_b, &[]);

                self.builder.switch_to_block(ok_b);
                self.builder.seal_block(ok_b);
                let vec = self.builder.ins().load(types::F32X4, MemFlags::new(), vh, 40);
                let l0 = self.builder.ins().extractlane(vec, 0);
                let l1 = self.builder.ins().extractlane(vec, 1);
                let l2 = self.builder.ins().extractlane(vec, 2);
                let l3 = self.builder.ins().extractlane(vec, 3);
                let s01 = self.builder.ins().fadd(l0, l1);
                let s23 = self.builder.ins().fadd(l2, l3);
                let sum = self.builder.ins().fadd(s01, s23);
                let bits = self.builder.ins().bitcast(types::I32, MemFlags::new(), sum);
                let out64 = self.builder.ins().uextend(types::I64, bits);
                self.builder.ins().jump(end_b, &[out64.into()]);

                self.builder.switch_to_block(oob_b);
                self.builder.seal_block(oob_b);
                let z0 = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().jump(end_b, &[z0.into()]);

                self.builder.switch_to_block(end_b);
                self.builder.seal_block(end_b);
                let out = self.builder.block_params(end_b)[0];
                self.flush_temps(&temps);
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }
}
