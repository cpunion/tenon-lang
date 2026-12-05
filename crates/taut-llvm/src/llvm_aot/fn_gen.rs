use super::*;

impl<'a> LlvmFnGen<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        alias_bases: &'a BTreeMap<String, TypeExpr>,
        records: &'a BTreeMap<String, LlvmRecordLayout>,
        record_names: &'a BTreeSet<String>,
        enum_names: &'a BTreeSet<String>,
        field_to_idx: &'a BTreeMap<String, usize>,
        enum_tags: &'a BTreeMap<String, i64>,
        enum_variants: &'a BTreeMap<String, LlvmEnumVariantLayout>,
        fn_metas: &'a BTreeMap<String, LlvmFnMeta>,
        syscall_map: &'a BTreeMap<String, &'static str>,
        layout_engine: &'a LayoutEngine,
        extern_fns: &'a BTreeMap<String, ExternFnDecl>,
        dyn_interfaces: &'a BTreeMap<String, DynInterfaceLayout>,
        vtable_ifaces: &'a BTreeMap<String, String>,
        proved_safe_indices: &'a BTreeSet<usize>,
        proved_no_overflow: &'a BTreeSet<usize>,
        non_escaping_vars: &'a BTreeMap<String, BTreeSet<String>>,
        stack_promotable_vars: &'a BTreeMap<String, BTreeSet<String>>,
        last_use_move_spans: &'a BTreeMap<String, BTreeSet<usize>>,
        non_escaping_pod_params: &'a BTreeSet<(String, usize)>,
        sret_pod_fns: &'a BTreeMap<String, LlvmRecordLayout>,
        opt_unboxed_fns: &'a BTreeSet<String>,
        opt_unboxed_methods: &'a BTreeMap<String, OptUnboxedMethodKind>,
        checked_overflow: bool,
        string_globals: &'a mut Vec<(String, String)>,
        string_intern: &'a mut BTreeMap<String, String>,
        unit_enum_tags: &'a mut BTreeSet<i64>,
        rcmask_globals: &'a mut Vec<(String, Vec<u64>)>,
        debug_sp_id: Option<u32>,
        dbg_locs: &'a mut Vec<(u32, u32, u32, u32)>,
        next_md_id: &'a mut u32,
    ) -> Self {
        Self {
            alias_bases,
            records,
            record_names,
            enum_names,
            field_to_idx,
            enum_tags,
            enum_variants,
            fn_metas,
            syscall_map,
            layout_engine,
            extern_fns,
            dyn_interfaces,
            vtable_ifaces,
            proved_safe_indices,
            proved_no_overflow,
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            non_escaping_pod_params,
            sret_pod_fns,
            opt_unboxed_fns,
            opt_unboxed_methods,
            checked_overflow,
            string_globals,
            string_intern,
            unit_enum_tags,
            rcmask_globals,
            debug_sp_id,
            dbg_locs,
            next_md_id,
            tmp: 0,
            lbl: 0,
            slot_id: 0,
            entry_allocas: String::new(),
            code: String::new(),
            var_ptrs: BTreeMap::new(),
            var_types: BTreeMap::new(),
            inout_vars: BTreeSet::new(),
            owned_rc_vars: BTreeSet::new(),
            borrowed_rc_vars: BTreeSet::new(),
            always_unique_vars: BTreeSet::new(),
            fresh_heap_unique_vars: BTreeSet::new(),
            known_flat_pod_list_vars: BTreeSet::new(),
            flat_pod_push_cache: BTreeMap::new(),
            always_unique_fields: BTreeSet::new(),
            pending_inout_unique_hoists: BTreeMap::new(),
            stack_promoted_locals: BTreeSet::new(),
            stack_record_allocas: BTreeMap::new(),
            stack_cstruct_allocas: BTreeMap::new(),
            interproc_uniqueness: &EMPTY_INTERPROC_UNIQUENESS,
            cur_stack_promotable: BTreeSet::new(),
            cur_last_use_move_spans: BTreeSet::new(),
            active_arena_mark: None,
            rc_scopes: Vec::new(),
            stack_rc_scopes: Vec::new(),
            temp_rc_scopes: Vec::new(),
            loop_stack: Vec::new(),
            fn_returns_rc: false,
            fn_ret_ty: None,
            sret_out: None,
            opt_unboxed_ret: false,
            self_var: None,
            cur_fn_preemptible: false,
            source_files: &[],
            drop_tags: &EMPTY_DROP_TAGS,
            has_drops: false,
            c_abi_arch: CAbiArch::from_triple(None),
            cross_unit_linkage: false,
            string_prefix: ".str.".to_string(),
            enable_trace: false,
            trace_active: false,
            target_cpu_attr: false,
            terminated: false,
        }
    }

    pub(super) fn emit_cstr_ptr_i64(&mut self, s: &str) -> String {
        let g = self.intern_string_global(s);
        let p = self.fresh_tmp();
        let i = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = getelementptr inbounds i8, ptr @{}, i64 40\n  {} = ptrtoint ptr {} to i64\n",
            p, g, i, p
        ));
        i
    }

    pub(super) fn source_file_for_span(&self, span: Span) -> String {
        self.source_files
            .get(span.file_id as usize)
            .cloned()
            .unwrap_or_else(|| "<input>".to_string())
    }

    pub(super) fn save_lexical(&self) -> LlvmSavedLexical {
        LlvmSavedLexical {
            var_ptrs: self.var_ptrs.clone(),
            var_types: self.var_types.clone(),
            owned_rc_vars: self.owned_rc_vars.clone(),
            borrowed_rc_vars: self.borrowed_rc_vars.clone(),
            known_flat_pod_list_vars: self.known_flat_pod_list_vars.clone(),
            stack_record_allocas: self.stack_record_allocas.clone(),
            stack_cstruct_allocas: self.stack_cstruct_allocas.clone(),
        }
    }

    pub(super) fn restore_lexical(&mut self, saved: LlvmSavedLexical) {
        self.var_ptrs = saved.var_ptrs;
        self.var_types = saved.var_types;
        self.owned_rc_vars = saved.owned_rc_vars;
        self.borrowed_rc_vars = saved.borrowed_rc_vars;
        self.known_flat_pod_list_vars = saved.known_flat_pod_list_vars;
        self.stack_record_allocas = saved.stack_record_allocas;
        self.stack_cstruct_allocas = saved.stack_cstruct_allocas;
    }

    pub(super) fn fresh_tmp(&mut self) -> String {
        self.tmp += 1;
        format!("%t{}", self.tmp)
    }

    pub(super) fn fresh_lbl(&mut self, prefix: &str) -> String {
        self.lbl += 1;
        format!("{}_{}", prefix, self.lbl)
    }

    pub(super) fn fresh_var_slot(&mut self, name: &str) -> String {
        self.slot_id += 1;
        let slot = format!("%v_{}_{}", sanitize(name), self.slot_id);
        self.entry_allocas
            .push_str(&format!("  {} = alloca i64\n  store i64 0, ptr {}\n", slot, slot));
        self.var_ptrs.insert(name.to_string(), slot.clone());
        self.stack_record_allocas.remove(name);
        self.stack_cstruct_allocas.remove(name);
        slot
    }

    pub(super) fn ensure_var_slot(&mut self, name: &str) -> String {
        if let Some(p) = self.var_ptrs.get(name) {
            return p.clone();
        }
        self.fresh_var_slot(name)
    }

    pub(super) fn intern_string_global(&mut self, s: &str) -> String {
        if let Some(g) = self.string_intern.get(s) {
            return g.clone();
        }
        let gname = format!("{}{}", self.string_prefix, self.string_globals.len());
        self.string_globals.push((gname.clone(), s.to_string()));
        self.string_intern.insert(s.to_string(), gname.clone());
        gname
    }

    pub(super) fn intern_rcmask_global(&mut self, words: &[u64]) -> String {
        for (existing_name, existing_words) in self.rcmask_globals.iter() {
            if existing_words.as_slice() == words {
                return existing_name.clone();
            }
        }
        let name = format!(".rcmask.{}.{}", self.string_prefix, self.rcmask_globals.len());
        self.rcmask_globals.push((name.clone(), words.to_vec()));
        name
    }

    pub(super) fn emit_unit_enum_const(&mut self, tag: i64) -> String {
        if self.drop_tags.contains(&tag) {
            let o = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @taut_rc_alloc(i64 {}, i64 0)\n",
                o, tag
            ));
            return o;
        }
        self.unit_enum_tags.insert(tag);
        let o = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = ptrtoint ptr @.unit_enum.{} to i64\n",
            o, tag
        ));
        o
    }

    pub(super) fn flush_temps(&mut self, temps: &[String]) {
        for v in temps.iter().rev() {
            self.code
                .push_str(&format!("  call void @__tn_rc_dec(i64 {})\n", v));
        }
    }

    pub(super) fn emit_cleanup_scopes_from(&mut self, from_depth: usize, skip_slot: Option<&str>) {
        let scopes: Vec<Vec<(String, String)>> = self.rc_scopes[from_depth..].to_vec();
        for scope in scopes.iter().rev() {
            for (_, slot) in scope.iter().rev() {
                if skip_slot == Some(slot.as_str()) {
                    continue;
                }
                let h = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = load i64, ptr {}\n  call void @__tn_rc_dec(i64 {})\n",
                    h, slot, h
                ));
            }
        }
        if from_depth < self.stack_rc_scopes.len() {
            let sscopes: Vec<Vec<(String, LlvmRecordLayout)>> =
                self.stack_rc_scopes[from_depth..].to_vec();
            for scope in sscopes.iter().rev() {
                for (slot, layout) in scope.iter().rev() {
                    if skip_slot == Some(slot.as_str()) {
                        continue;
                    }
                    let h = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = load i64, ptr {}\n", h, slot));
                    for fi in 0..layout.fields.len() {
                        if ((layout.rc_mask >> fi) & 1) != 0 {
                            let fv = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n  call void @__tn_rc_dec(i64 {})\n",
                                fv, h, fi, fv
                            ));
                        }
                    }
                }
            }
        }
    }

    pub(super) fn emit_cleanup_temp_scopes_from(&mut self, from_depth: usize) {
        let scopes: Vec<Vec<String>> = self.temp_rc_scopes[from_depth..].to_vec();
        for scope in scopes.iter().rev() {
            for val in scope.iter().rev() {
                self.code
                    .push_str(&format!("  call void @__tn_rc_dec(i64 {})\n", val));
            }
        }
    }

    pub(super) fn find_owned_slot_in_scopes(&self, slot: &str, from_depth: usize) -> bool {
        self.rc_scopes[from_depth..]
            .iter()
            .any(|sc| sc.iter().any(|(_, s)| s == slot))
    }

    pub(super) fn type_is_rc(&self, ty: &TypeExpr) -> bool {
        is_rc_type_expr(ty, self.alias_bases, self.record_names, self.enum_names)
    }

    pub(super) fn dbg_suffix(&mut self, span: Span) -> String {
        if let Some(sp_id) = self.debug_sp_id {
            let line = span.line.max(1) as u32;
            let col = span.col.max(1) as u32;
            let loc_id = *self.next_md_id;
            *self.next_md_id += 1;
            self.dbg_locs.push((loc_id, line, col, sp_id));
            format!(", !dbg !{}", loc_id)
        } else {
            String::new()
        }
    }

    pub(super) fn list_elem_ty(&self, ty: &TypeExpr) -> Option<TypeExpr> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        match resolved {
            TypeExpr::Array { elem, .. } => Some(*elem),
            TypeExpr::Named { name, args, .. } if name == "List" && !args.is_empty() => {
                Some(args[0].clone())
            }
            _ => None,
        }
    }

    pub(super) fn array_layout(&self, ty: &TypeExpr) -> Option<(TypeExpr, usize, usize, bool)> {
        if let TypeExpr::Array { elem, len, .. } = resolve_alias_ty(ty, self.alias_bases) {
            let is_rc = self.type_is_rc(&elem) && !self.is_c_value_type(&elem);
            let stride = if is_rc {
                8
            } else {
                self.layout_engine.size_and_align(&elem).0.max(1)
            };
            return Some((*elem, len, stride, is_rc));
        }
        None
    }

    pub(super) fn is_c_value_type(&self, ty: &TypeExpr) -> bool {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => self
                .records
                .get(&name)
                .is_some_and(|r| r.c_layout.is_some()),
            TypeExpr::Array { elem, .. } => !self.type_is_rc(&elem) || self.is_c_value_type(&elem),
            _ => false,
        }
    }

    pub(super) fn ptr_pointee_ty(&self, ty: &TypeExpr) -> Option<TypeExpr> {
        if let TypeExpr::Named { name, args, .. } = resolve_alias_ty(ty, self.alias_bases) {
            if (name == "Ptr" || name == "MutPtr") && !args.is_empty() {
                return Some(args[0].clone());
            }
            if name == "CStr" {
                return Some(named_ty("UInt8"));
            }
        }
        None
    }

    pub(super) fn scalar_kind_of_expr(&self, expr: &Expr) -> Option<ScalarKind> {
        let ty = self.infer_expr_type(expr);
        if let Some(sk) = scalar_kind_of_ty(&ty, self.alias_bases) {
            return Some(sk);
        }
        match &expr.kind {
            ExprKind::Float(_) => Some(ScalarKind::F64),
            ExprKind::Cast { ty, .. } => scalar_kind_of_ty(ty, self.alias_bases),
            ExprKind::TryCast { .. } => None,
            ExprKind::Unary { op: UnOp::Neg | UnOp::BitNot, expr: inner } => {
                self.scalar_kind_of_expr(inner)
            }
            ExprKind::Binary { op, left, right }
                if matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Div
                        | BinOp::Mod
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Shl
                        | BinOp::Shr
                ) =>
            {
                let lk = self.scalar_kind_of_expr(left);
                let rk = self.scalar_kind_of_expr(right);
                match (lk, rk) {
                    (Some(ScalarKind::I64), Some(k)) if k != ScalarKind::I64 && matches!(left.kind, ExprKind::Int(_)) => Some(k),
                    (Some(k), _) => Some(k),
                    (None, k) => k,
                }
            }
            _ => None,
        }
    }

    pub(super) fn normalize_scalar(&mut self, val: &str, kind: ScalarKind) -> String {
        match kind {
            ScalarKind::I8 | ScalarKind::U8 | ScalarKind::I16 | ScalarKind::U16 | ScalarKind::I32 | ScalarKind::U32 => {
                let ity = match kind {
                    ScalarKind::I8 | ScalarKind::U8 => "i8",
                    ScalarKind::I16 | ScalarKind::U16 => "i16",
                    _ => "i32",
                };
                let ext = if kind.is_unsigned() { "zext" } else { "sext" };
                let tr = self.fresh_tmp();
                let ex = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to {}\n  {} = {} {} {} to i64\n",
                    tr, val, ity, ex, ext, ity, tr
                ));
                ex
            }
            ScalarKind::I64 | ScalarKind::U64 | ScalarKind::F16 | ScalarKind::BF16 | ScalarKind::F32 | ScalarKind::F64 => val.to_string(),
        }
    }

    pub(super) fn emit_mem_load_ptr(
        &mut self,
        base_ptr: &str,
        byte_off: i64,
        ty: &TypeExpr,
        volatile: bool,
    ) -> Result<String, String> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        let ptr = if byte_off == 0 {
            base_ptr.to_string()
        } else {
            let gp = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = getelementptr inbounds i8, ptr {}, i64 {}\n",
                gp, base_ptr, byte_off
            ));
            gp
        };
        if self.is_c_value_type(&resolved) {
            let (sz, _) = self.layout_engine.size_and_align(&resolved);
            let obj = self.fresh_tmp();
            let dst_i = self.fresh_tmp();
            let dst_p = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                obj, sz, dst_i, obj, dst_p, dst_i, dst_p, ptr, sz
            ));
            return Ok(obj);
        }
        let vol = if volatile { "volatile " } else { "" };
        let sk = scalar_kind_of_ty(&resolved, self.alias_bases);
        let (ity, ext) = match sk {
            Some(ScalarKind::I8) => ("i8", Some("sext")),
            Some(ScalarKind::U8) => ("i8", Some("zext")),
            Some(ScalarKind::I16) => ("i16", Some("sext")),
            Some(ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => ("i16", Some("zext")),
            Some(ScalarKind::I32) => ("i32", Some("sext")),
            Some(ScalarKind::U32 | ScalarKind::F32) => ("i32", Some("zext")),
            None if matches!(&resolved, TypeExpr::Named { name, .. } if name == "Bool") => {
                ("i8", Some("zext"))
            }
            _ => ("i64", None),
        };
        let ld = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = load {}{}, ptr {}, align 1\n",
            ld, vol, ity, ptr
        ));
        if let Some(ex_op) = ext {
            let out = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = {} {} {} to i64\n",
                out, ex_op, ity, ld
            ));
            Ok(out)
        } else {
            Ok(ld)
        }
    }

    pub(super) fn emit_mem_load(
        &mut self,
        base_ptr_i64: &str,
        byte_off: i64,
        ty: &TypeExpr,
        volatile: bool,
    ) -> Result<String, String> {
        let bp = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = inttoptr i64 {} to ptr\n", bp, base_ptr_i64));
        self.emit_mem_load_ptr(&bp, byte_off, ty, volatile)
    }

    pub(super) fn emit_mem_store_ptr(
        &mut self,
        base_ptr: &str,
        byte_off: i64,
        val_i64: &str,
        ty: &TypeExpr,
        volatile: bool,
    ) -> Result<(), String> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        let ptr = if byte_off == 0 {
            base_ptr.to_string()
        } else {
            let gp = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = getelementptr inbounds i8, ptr {}, i64 {}\n",
                gp, base_ptr, byte_off
            ));
            gp
        };
        if self.is_c_value_type(&resolved) {
            let (sz, _) = self.layout_engine.size_and_align(&resolved);
            let src_i = self.fresh_tmp();
            let src_p = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                src_i, val_i64, src_p, src_i, ptr, src_p, sz
            ));
            return Ok(());
        }
        let vol = if volatile { "volatile " } else { "" };
        let sk = scalar_kind_of_ty(&resolved, self.alias_bases);
        let ity = match sk {
            Some(ScalarKind::I8 | ScalarKind::U8) => "i8",
            Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => "i16",
            Some(ScalarKind::I32 | ScalarKind::U32 | ScalarKind::F32) => "i32",
            None if matches!(&resolved, TypeExpr::Named { name, .. } if name == "Bool") => "i8",
            _ => "i64",
        };
        if ity == "i64" {
            self.code.push_str(&format!(
                "  store {}i64 {}, ptr {}, align 1\n",
                vol, val_i64, ptr
            ));
        } else {
            let tr = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = trunc i64 {} to {}\n  store {}{} {}, ptr {}, align 1\n",
                tr, val_i64, ity, vol, ity, tr, ptr
            ));
        }
        Ok(())
    }

    pub(super) fn emit_mem_store(
        &mut self,
        base_ptr_i64: &str,
        byte_off: i64,
        val_i64: &str,
        ty: &TypeExpr,
        volatile: bool,
    ) -> Result<(), String> {
        let bp = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = inttoptr i64 {} to ptr\n", bp, base_ptr_i64));
        self.emit_mem_store_ptr(&bp, byte_off, val_i64, ty, volatile)
    }

    pub(super) fn emit_f16_to_float(&mut self, val_i64: &str) -> String {
        let t = self.fresh_tmp();
        let h = self.fresh_tmp();
        let f = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = trunc i64 {} to i16\n  {} = bitcast i16 {} to half\n  {} = fpext half {} to float\n",
            t, val_i64, h, t, f, h
        ));
        f
    }

    pub(super) fn emit_float_to_f16(&mut self, val_f32: &str) -> String {
        let h = self.fresh_tmp();
        let b = self.fresh_tmp();
        let z = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = fptrunc float {} to half\n  {} = bitcast half {} to i16\n  {} = zext i16 {} to i64\n",
            h, val_f32, b, h, z, b
        ));
        z
    }

    pub(super) fn emit_bf16_to_float(&mut self, val_i64: &str) -> String {
        let t = self.fresh_tmp();
        let z = self.fresh_tmp();
        let s = self.fresh_tmp();
        let f = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = trunc i64 {} to i16\n  {} = zext i16 {} to i32\n  {} = shl i32 {}, 16\n  {} = bitcast i32 {} to float\n",
            t, val_i64, z, t, s, z, f, s
        ));
        f
    }

    pub(super) fn emit_float_to_bf16(&mut self, val_f32: &str) -> String {
        let b = self.fresh_tmp();
        let hi = self.fresh_tmp();
        let lsb = self.fresh_tmp();
        let bias = self.fresh_tmp();
        let rnd = self.fresh_tmp();
        let sh = self.fresh_tmp();
        let m = self.fresh_tmp();
        let z = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = bitcast float {} to i32\n  {} = lshr i32 {}, 16\n  {} = and i32 {}, 1\n  {} = add i32 {}, 32767\n  {} = add i32 {}, {}\n  {} = lshr i32 {}, 16\n  {} = and i32 {}, 65535\n  {} = zext i32 {} to i64\n",
            b, val_f32, hi, b, lsb, hi, bias, lsb, rnd, b, bias, sh, rnd, m, sh, z, m
        ));
        z
    }

    pub(super) fn emit_cast(&mut self, val: &str, src_ty: &TypeExpr, dst_ty: &TypeExpr) -> String {
        let src_base = resolve_alias_ty(src_ty, self.alias_bases);
        let dst_base = resolve_alias_ty(dst_ty, self.alias_bases);
        let src_sk = scalar_kind_of_ty(&src_base, self.alias_bases);
        let dst_sk = scalar_kind_of_ty(&dst_base, self.alias_bases);

        if matches!(&dst_base, TypeExpr::Named { name, .. } if name == "Bool") {
            let c = self.fresh_tmp();
            let z = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n",
                c, val, z, c
            ));
            return z;
        }
        match (src_sk, dst_sk) {
            (Some(ScalarKind::F16), Some(ScalarKind::F16))
            | (Some(ScalarKind::BF16), Some(ScalarKind::BF16)) => val.to_string(),
            (Some(ScalarKind::F16), Some(ScalarKind::F32)) => {
                let f = self.emit_f16_to_float(val);
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    b, f, z, b
                ));
                z
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F32)) => {
                let f = self.emit_bf16_to_float(val);
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    b, f, z, b
                ));
                z
            }
            (Some(ScalarKind::F16), Some(ScalarKind::F64)) => {
                let f = self.emit_f16_to_float(val);
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fpext float {} to double\n  {} = bitcast double {} to i64\n",
                    d, f, b, d
                ));
                b
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F64)) => {
                let f = self.emit_bf16_to_float(val);
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fpext float {} to double\n  {} = bitcast double {} to i64\n",
                    d, f, b, d
                ));
                b
            }
            (Some(ScalarKind::F64), Some(ScalarKind::F16)) => {
                let d = self.fresh_tmp();
                let f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = fptrunc double {} to float\n",
                    d, val, f, d
                ));
                self.emit_float_to_f16(&f)
            }
            (Some(ScalarKind::F64), Some(ScalarKind::BF16)) => {
                let d = self.fresh_tmp();
                let f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = fptrunc double {} to float\n",
                    d, val, f, d
                ));
                self.emit_float_to_bf16(&f)
            }
            (Some(ScalarKind::F32), Some(ScalarKind::F16)) => {
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                    t, val, f, t
                ));
                self.emit_float_to_f16(&f)
            }
            (Some(ScalarKind::F32), Some(ScalarKind::BF16)) => {
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                    t, val, f, t
                ));
                self.emit_float_to_bf16(&f)
            }
            (Some(ScalarKind::F16), Some(ScalarKind::BF16)) => {
                let f = self.emit_f16_to_float(val);
                self.emit_float_to_bf16(&f)
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F16)) => {
                let f = self.emit_bf16_to_float(val);
                self.emit_float_to_f16(&f)
            }
            (Some(ScalarKind::F16), Some(dk)) if dk.is_int() => {
                let f = self.emit_f16_to_float(val);
                let i = self.fresh_tmp();
                let op = if dk.is_unsigned() { "fptoui" } else { "fptosi" };
                self.code.push_str(&format!("  {} = {} float {} to i64\n", i, op, f));
                self.normalize_scalar(&i, dk)
            }
            (Some(ScalarKind::BF16), Some(dk)) if dk.is_int() => {
                let f = self.emit_bf16_to_float(val);
                let i = self.fresh_tmp();
                let op = if dk.is_unsigned() { "fptoui" } else { "fptosi" };
                self.code.push_str(&format!("  {} = {} float {} to i64\n", i, op, f));
                self.normalize_scalar(&i, dk)
            }
            (sk, Some(ScalarKind::F16)) if sk != Some(ScalarKind::F16) => {
                let f = self.fresh_tmp();
                let op = if sk.is_some_and(|k| k.is_unsigned()) { "uitofp" } else { "sitofp" };
                self.code.push_str(&format!("  {} = {} i64 {} to float\n", f, op, val));
                self.emit_float_to_f16(&f)
            }
            (sk, Some(ScalarKind::BF16)) if sk != Some(ScalarKind::BF16) => {
                let f = self.fresh_tmp();
                let op = if sk.is_some_and(|k| k.is_unsigned()) { "uitofp" } else { "sitofp" };
                self.code.push_str(&format!("  {} = {} i64 {} to float\n", f, op, val));
                self.emit_float_to_bf16(&f)
            }
            (Some(ScalarKind::F64), Some(ScalarKind::F32)) => {
                let d = self.fresh_tmp();
                let f = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = fptrunc double {} to float\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    d, val, f, d, b, f, z, b
                ));
                z
            }
            (Some(ScalarKind::F32), Some(ScalarKind::F64)) => {
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = fpext float {} to double\n  {} = bitcast double {} to i64\n",
                    t, val, f, t, d, f, b, d
                ));
                b
            }
            (Some(ScalarKind::F64), Some(dk)) if dk.is_int() => {
                let d = self.fresh_tmp();
                let i = self.fresh_tmp();
                let op = if dk.is_unsigned() { "fptoui" } else { "fptosi" };
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = {} double {} to i64\n",
                    d, val, i, op, d
                ));
                self.normalize_scalar(&i, dk)
            }
            (Some(ScalarKind::F32), Some(dk)) if dk.is_int() => {
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                let i = self.fresh_tmp();
                let op = if dk.is_unsigned() { "fptoui" } else { "fptosi" };
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = {} float {} to i64\n",
                    t, val, f, t, i, op, f
                ));
                self.normalize_scalar(&i, dk)
            }
            (sk, Some(ScalarKind::F64)) if sk != Some(ScalarKind::F64) => {
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                let op = if sk.is_some_and(|k| k.is_unsigned()) { "uitofp" } else { "sitofp" };
                self.code.push_str(&format!(
                    "  {} = {} i64 {} to double\n  {} = bitcast double {} to i64\n",
                    d, op, val, b, d
                ));
                b
            }
            (sk, Some(ScalarKind::F32)) if sk != Some(ScalarKind::F32) => {
                let f = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                let op = if sk.is_some_and(|k| k.is_unsigned()) { "uitofp" } else { "sitofp" };
                self.code.push_str(&format!(
                    "  {} = {} i64 {} to float\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    f, op, val, b, f, z, b
                ));
                z
            }
            (_, Some(dk)) => self.normalize_scalar(val, dk),
            _ => val.to_string(),
        }
    }

    pub(super) fn emit_extern_c_call(
        &mut self,
        ef: &ExternFnDecl,
        args: &[CallArg],
    ) -> Result<String, String> {
        let tscope = self.temp_rc_scopes.len();
        self.temp_rc_scopes.push(Vec::new());
        let mut c_args = Vec::with_capacity(args.len() + 2);

        let ret_struct = ef
            .ret_ty
            .as_ref()
            .and_then(|rt| c_struct_layout_of_ty(rt, self.alias_bases, self.records))
            .map(|lay| {
                let mode = classify_c_struct_abi(self.c_abi_arch, &lay, self.alias_bases, self.records);
                (lay, mode)
            });

        let mut sret_slot: Option<(String, usize)> = None;
        if let Some((lay, CAbiStructMode::Indirect { size, align, .. })) = &ret_struct {
            self.slot_id += 1;
            let sret_p = format!("%csret_{}", self.slot_id);
            self.entry_allocas.push_str(&format!(
                "  {} = alloca [{} x i8], align {}\n",
                sret_p, size, align
            ));
            c_args.push(format!("ptr sret([{} x i8]) align {} {}", size, align, sret_p));
            sret_slot = Some((sret_p, lay.size));
        }

        for (i, a) in args.iter().enumerate() {
            let mut atemps = Vec::new();
            let raw = self.lower_expr_borrowed(&a.value, &mut atemps)?;
            if self.terminated {
                self.temp_rc_scopes.pop();
                return Ok("0".into());
            }
            self.temp_rc_scopes[tscope].extend(atemps);
            if let Some(p) = ef.params.get(i) {
                if let Some(lay) = c_struct_layout_of_ty(&p.ty, self.alias_bases, self.records) {
                    let mode = classify_c_struct_abi(self.c_abi_arch, &lay, self.alias_bases, self.records);
                    let dpi = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n",
                        dpi, raw, dp, dpi
                    ));
                    match mode {
                        CAbiStructMode::Direct { llvm_ty, slot_bytes } => {
                            let alloc_sz = slot_bytes.max(lay.size).max(8);
                            self.slot_id += 1;
                            let tmp = format!("%carg_s_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [{} x i8], align {}\n",
                                tmp,
                                alloc_sz,
                                lay.align.max(8)
                            ));
                            let val = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  store [{} x i8] zeroinitializer, ptr {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n  {} = load {}, ptr {}\n",
                                alloc_sz, tmp, tmp, dp, lay.size, val, llvm_ty, tmp
                            ));
                            c_args.push(format!("{} {}", llvm_ty, val));
                        }
                        CAbiStructMode::Pair { eb0, eb1 } => {
                            self.slot_id += 1;
                            let tmp = format!("%carg_p_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [16 x i8], align 8\n",
                                tmp
                            ));
                            let v0 = self.fresh_tmp();
                            let p1 = self.fresh_tmp();
                            let v1 = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  store [16 x i8] zeroinitializer, ptr {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n  {} = load {}, ptr {}\n  {} = getelementptr i8, ptr {}, i64 8\n  {} = load {}, ptr {}\n",
                                tmp, tmp, dp, lay.size, v0, eb0, tmp, p1, tmp, v1, eb1, p1
                            ));
                            c_args.push(format!("{} {}", eb0, v0));
                            c_args.push(format!("{} {}", eb1, v1));
                        }
                        CAbiStructMode::Indirect { size, align, use_byval } => {
                            self.slot_id += 1;
                            let tmp = format!("%carg_b_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [{} x i8], align {}\n",
                                tmp, size, align
                            ));
                            self.code.push_str(&format!(
                                "  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                                tmp, dp, lay.size
                            ));
                            if use_byval {
                                c_args.push(format!("ptr byval([{} x i8]) align {} {}", size, align, tmp));
                            } else {
                                c_args.push(format!("ptr {}", tmp));
                            }
                        }
                    }
                    continue;
                }
            }
            let cty = if let Some(p) = ef.params.get(i) {
                llvm_c_abi_type(&p.ty, self.alias_bases)
            } else {
                // Variadic extra argument: promote C default promotions
                let aty = self.infer_expr_type(&a.value);
                match llvm_c_abi_type(&aty, self.alias_bases) {
                    "float" => "double",
                    "i8" | "i16" | "i1" => "i32",
                    other => other,
                }
            };
            let cv = match cty {
                "i8" | "i16" | "i32" => {
                    let t = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = trunc i64 {} to {}\n", t, raw, cty));
                    t
                }
                "i1" => {
                    let t = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = icmp ne i64 {}, 0\n", t, raw));
                    t
                }
                "float" => {
                    let t = self.fresh_tmp();
                    let f = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                        t, raw, f, t
                    ));
                    f
                }
                "double" => {
                    let d = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = bitcast i64 {} to double\n", d, raw));
                    d
                }
                "ptr" => {
                    let p = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = inttoptr i64 {} to ptr\n", p, raw));
                    p
                }
                _ => raw,
            };
            c_args.push(format!("{} {}", cty, cv));
        }
        let temps = self.temp_rc_scopes.pop().unwrap();
        let (ret_llvm, decl_ptypes) = llvm_c_decl_sig(
            &ef.params,
            ef.ret_ty.as_ref(),
            ef.is_variadic,
            self.c_abi_arch,
            self.alias_bases,
            self.records,
        );
        let sig_str = if ef.is_variadic {
            format!("{} ({})", ret_llvm, decl_ptypes.join(", "))
        } else {
            ret_llvm.clone()
        };

        let out = if let Some((lay, mode)) = ret_struct {
            let res_obj = self.fresh_tmp();
            let dst_dpi = self.fresh_tmp();
            let dst_dp = self.fresh_tmp();
            match mode {
                CAbiStructMode::Direct { llvm_ty, slot_bytes } => {
                    let rv = self.fresh_tmp();
                    self.slot_id += 1;
                    let tmp = format!("%cret_s_{}", self.slot_id);
                    let alloc_sz = slot_bytes.max(lay.size).max(8);
                    self.entry_allocas.push_str(&format!(
                        "  {} = alloca [{} x i8], align {}\n",
                        tmp,
                        alloc_sz,
                        lay.align.max(8)
                    ));
                    self.code.push_str(&format!(
                        "  {} = call {} @{}({})\n  store {} {}, ptr {}\n  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        rv, sig_str, ef.name, c_args.join(", "),
                        llvm_ty, rv, tmp,
                        res_obj, lay.size,
                        dst_dpi, res_obj,
                        dst_dp, dst_dpi,
                        dst_dp, tmp, lay.size
                    ));
                    res_obj
                }
                CAbiStructMode::Pair { eb0, eb1 } => {
                    let rv = self.fresh_tmp();
                    let r0 = self.fresh_tmp();
                    let r1 = self.fresh_tmp();
                    let p1 = self.fresh_tmp();
                    self.slot_id += 1;
                    let tmp = format!("%cret_p_{}", self.slot_id);
                    self.entry_allocas.push_str(&format!(
                        "  {} = alloca [16 x i8], align 8\n",
                        tmp
                    ));
                    self.code.push_str(&format!(
                        "  {} = call {} @{}({})\n  {} = extractvalue {{ {}, {} }} {}, 0\n  {} = extractvalue {{ {}, {} }} {}, 1\n  store {} {}, ptr {}\n  {} = getelementptr i8, ptr {}, i64 8\n  store {} {}, ptr {}\n  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        rv, sig_str, ef.name, c_args.join(", "),
                        r0, eb0, eb1, rv,
                        r1, eb0, eb1, rv,
                        eb0, r0, tmp,
                        p1, tmp,
                        eb1, r1, p1,
                        res_obj, lay.size,
                        dst_dpi, res_obj,
                        dst_dp, dst_dpi,
                        dst_dp, tmp, lay.size
                    ));
                    res_obj
                }
                CAbiStructMode::Indirect { .. } => {
                    let (sret_p, copy_sz) = sret_slot.unwrap();
                    self.code.push_str(&format!(
                        "  call {} @{}({})\n  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        sig_str, ef.name, c_args.join(", "),
                        res_obj, copy_sz,
                        dst_dpi, res_obj,
                        dst_dp, dst_dpi,
                        dst_dp, sret_p, copy_sz
                    ));
                    res_obj
                }
            }
        } else if ret_llvm == "void" {
            self.code.push_str(&format!(
                "  call {} @{}({})\n",
                sig_str,
                ef.name,
                c_args.join(", ")
            ));
            "0".to_string()
        } else {
            let rv = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call {} @{}({})\n",
                rv,
                sig_str,
                ef.name,
                c_args.join(", ")
            ));
            let sk = ef
                .ret_ty
                .as_ref()
                .and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
            match ret_llvm.as_str() {
                "i8" | "i16" | "i32" => {
                    let ext = if sk.is_some_and(|k| k.is_unsigned()) { "zext" } else { "sext" };
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = {} {} {} to i64\n", o, ext, ret_llvm, rv));
                    o
                }
                "i1" => {
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = zext i1 {} to i64\n", o, rv));
                    o
                }
                "float" => {
                    let b = self.fresh_tmp();
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                        b, rv, o, b
                    ));
                    o
                }
                "double" => {
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = bitcast double {} to i64\n", o, rv));
                    o
                }
                "ptr" => {
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = ptrtoint ptr {} to i64\n", o, rv));
                    o
                }
                _ => rv,
            }
        };
        self.flush_temps(&temps);
        Ok(out)
    }

    /// Returns `(llvm_vec_ty, elem_byte_size, flat_tag)` if `ty` is `List[SimdVec]`
    /// eligible for contiguous unboxed value-type specialization (zero pointer chasing, zero child RC).
    pub(super) fn flat_simd_list_info(&self, ty: &TypeExpr) -> Option<(&'static str, usize, i64)> {
        let elem = self.list_elem_ty(ty)?;
        self.simd_elem_info(&elem)
    }

    /// Returns `Some(is_signed)` if `ty` is a compact 2-byte scalar list
    /// (`List[Float16]`, `List[BFloat16]`, `List[Int16]`, `List[UInt16]`, stored flat with tag 20, 2 bytes/elem).
    pub(super) fn flat_scalar2_list_info(&self, ty: &TypeExpr) -> Option<bool> {
        let elem = self.list_elem_ty(ty)?;
        self.scalar2_elem_info(&elem)
    }

    pub(super) fn scalar2_elem_info(&self, ty: &TypeExpr) -> Option<bool> {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => match name.as_str() {
                "Int16" => Some(true),
                "UInt16" | "Float16" | "BFloat16" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn emit_flat_scalar2_load(
        &mut self,
        list_val: &str,
        idx_val: &str,
        is_signed: bool,
        is_safe: bool,
    ) -> String {
        let ext = if is_signed { "sext" } else { "zext" };
        if is_safe {
            let base = self.fresh_tmp();
            let data = self.fresh_tmp();
            let ep = self.fresh_tmp();
            let v16 = self.fresh_tmp();
            let res = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  {} = load i16, ptr {}, align 2, !tbaa !16\n  {} = {} i16 {} to i64\n",
                base, list_val, data, base, ep, data, idx_val, v16, ep, res, ext, v16
            ));
            res
        } else {
            self.slot_id += 1;
            let rslot = format!("%fs2_{}", self.slot_id);
            self.entry_allocas.push_str(&format!("  {} = alloca i64, align 8\n", rslot));
            let chk_l = self.fresh_lbl("fs2_chk");
            let ok_l = self.fresh_lbl("fs2_ok");
            let oob_l = self.fresh_lbl("fs2_oob");
            let end_l = self.fresh_lbl("fs2_end");
            let nz = self.fresh_tmp();
            let base = self.fresh_tmp();
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            let data = self.fresh_tmp();
            let ep = self.fresh_tmp();
            let v16 = self.fresh_tmp();
            let v64 = self.fresh_tmp();
            let out = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  {} = load i16, ptr {}, align 2, !tbaa !16\n  {} = {} i16 {} to i64\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  store i64 0, ptr {}, align 8\n  br label %{}\n{}:\n  {} = load i64, ptr {}, align 8\n",
                nz, list_val, nz, chk_l, oob_l,
                chk_l, base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, oob_l,
                ok_l, data, base, ep, data, idx_val, v16, ep, v64, ext, v16, v64, rslot, end_l,
                oob_l, rslot, end_l,
                end_l, out, rslot
            ));
            out
        }
    }

    pub(super) fn emit_flat_scalar2_store(
        &mut self,
        list_val: &str,
        idx_val: &str,
        val_i64: &str,
        is_safe: bool,
    ) {
        let v16 = self.fresh_tmp();
        self.code.push_str(&format!("  {} = trunc i64 {} to i16\n", v16, val_i64));
        let base = self.fresh_tmp();
        let data = self.fresh_tmp();
        let ep = self.fresh_tmp();
        if is_safe {
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  store i16 {}, ptr {}, align 2, !tbaa !16\n",
                base, list_val, data, base, ep, data, idx_val, v16, ep
            ));
        } else {
            let ok_l = self.fresh_lbl("fs2s_ok");
            let end_l = self.fresh_lbl("fs2s_end");
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  store i16 {}, ptr {}, align 2, !tbaa !16\n  br label %{}\n{}:\n",
                base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, end_l,
                ok_l, data, base, ep, data, idx_val, v16, ep, end_l, end_l
            ));
        }
    }

    /// Returns `Some(is_signed)` if `ty` is a compact 4-byte scalar list
    /// (`List[Int32]`, `List[UInt32]`, or `List[Float32]`, stored flat with tag 19, 4 bytes/elem).
    pub(super) fn flat_scalar4_list_info(&self, ty: &TypeExpr) -> Option<bool> {
        let elem = self.list_elem_ty(ty)?;
        self.scalar4_elem_info(&elem)
    }

    pub(super) fn scalar4_elem_info(&self, ty: &TypeExpr) -> Option<bool> {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => match name.as_str() {
                "Int32" => Some(true),
                "UInt32" | "Float32" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn emit_flat_scalar4_load(
        &mut self,
        list_val: &str,
        idx_val: &str,
        is_signed: bool,
        is_safe: bool,
    ) -> String {
        let ext = if is_signed { "sext" } else { "zext" };
        if is_safe {
            let base = self.fresh_tmp();
            let data = self.fresh_tmp();
            let ep = self.fresh_tmp();
            let v32 = self.fresh_tmp();
            let res = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  {} = load i32, ptr {}, align 4, !tbaa !16\n  {} = {} i32 {} to i64\n",
                base, list_val, data, base, ep, data, idx_val, v32, ep, res, ext, v32
            ));
            res
        } else {
            self.slot_id += 1;
            let rslot = format!("%fs4_{}", self.slot_id);
            self.entry_allocas.push_str(&format!("  {} = alloca i64, align 8\n", rslot));
            let chk_l = self.fresh_lbl("fs4_chk");
            let ok_l = self.fresh_lbl("fs4_ok");
            let oob_l = self.fresh_lbl("fs4_oob");
            let end_l = self.fresh_lbl("fs4_end");
            let nz = self.fresh_tmp();
            let base = self.fresh_tmp();
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            let data = self.fresh_tmp();
            let ep = self.fresh_tmp();
            let v32 = self.fresh_tmp();
            let v64 = self.fresh_tmp();
            let out = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  {} = load i32, ptr {}, align 4, !tbaa !16\n  {} = {} i32 {} to i64\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  store i64 0, ptr {}, align 8\n  br label %{}\n{}:\n  {} = load i64, ptr {}, align 8\n",
                nz, list_val, nz, chk_l, oob_l,
                chk_l, base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, oob_l,
                ok_l, data, base, ep, data, idx_val, v32, ep, v64, ext, v32, v64, rslot, end_l,
                oob_l, rslot, end_l,
                end_l, out, rslot
            ));
            out
        }
    }

    pub(super) fn emit_flat_scalar4_store(
        &mut self,
        list_val: &str,
        idx_val: &str,
        val_i64: &str,
        is_safe: bool,
    ) {
        let v32 = self.fresh_tmp();
        self.code.push_str(&format!("  {} = trunc i64 {} to i32\n", v32, val_i64));
        let base = self.fresh_tmp();
        let data = self.fresh_tmp();
        let ep = self.fresh_tmp();
        if is_safe {
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  store i32 {}, ptr {}, align 4, !tbaa !16\n",
                base, list_val, data, base, ep, data, idx_val, v32, ep
            ));
        } else {
            let ok_l = self.fresh_lbl("fs4s_ok");
            let end_l = self.fresh_lbl("fs4s_end");
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  store i32 {}, ptr {}, align 4, !tbaa !16\n  br label %{}\n{}:\n",
                base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, end_l,
                ok_l, data, base, ep, data, idx_val, v32, ep, end_l, end_l
            ));
        }
    }

    pub(super) fn pod_record_elem_info(&self, ty: &TypeExpr) -> Option<LlvmRecordLayout> {
        pod_record_layout_of_ty(ty, self.alias_bases, self.records)
    }

    /// Returns `Some(layout)` if `ty` is `List[PodRecord]` where `PodRecord` has 1..=8 pure scalar
    /// (non-RC, non-`repr(C)`) fields, stored contiguously inline with `TAG_FLAT_POD_LIST = 21`.
    pub(super) fn flat_pod_record_list_info(&self, ty: &TypeExpr) -> Option<LlvmRecordLayout> {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, args, .. } if name == "List" && args.len() == 1 => {
                self.pod_record_elem_info(&args[0])
            }
            _ => None,
        }
    }

    /// Allocates an entry-block stack `TautObj` (`rc = -2`, immortal sentinel) for a non-escaping
    /// small POD record, returning `(obj_i64_ptrtoint, fields_ptr)`.
    pub(super) fn emit_alloc_stack_unique_record(
        &mut self,
        layout: &LlvmRecordLayout,
    ) -> (String, String) {
        let nfields = layout.fields.len();
        let nwords = 5 + nfields.max(1);
        self.slot_id += 1;
        let stk_arr = format!("%stkuniq_{}", self.slot_id);
        self.entry_allocas
            .push_str(&format!("  {} = alloca [{} x i64], align 8\n", stk_arr, nwords));
        let p_rc = self.fresh_tmp();
        let p_tag = self.fresh_tmp();
        let p_len = self.fresh_tmp();
        let p_cap = self.fresh_tmp();
        let p_mask = self.fresh_tmp();
        let fields_ptr = self.fresh_tmp();
        let obj = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n  store i64 1, ptr {}, align 8, !tbaa !6\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 1\n  store i64 {}, ptr {}, align 8, !tbaa !7\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 2\n  store i64 {}, ptr {}, align 8, !tbaa !8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 3\n  store i64 {}, ptr {}, align 8, !tbaa !12\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 4\n  store i64 {}, ptr {}, align 8, !tbaa !9\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 5\n  {} = ptrtoint ptr {} to i64\n",
            p_rc, nwords, stk_arr, p_rc,
            p_tag, nwords, stk_arr, layout.tag, p_tag,
            p_len, nwords, stk_arr, nfields, p_len,
            p_cap, nwords, stk_arr, nfields.max(1), p_cap,
            p_mask, nwords, stk_arr, layout.rc_mask, p_mask,
            fields_ptr, nwords, stk_arr,
            obj, stk_arr
        ));
        (obj, fields_ptr)
    }

    pub(super) fn emit_alloc_stack_pod_record(&mut self, layout: &LlvmRecordLayout) -> (String, String, String, usize) {
        let nfields = layout.fields.len();
        let nwords = 5 + nfields.max(1);
        self.slot_id += 1;
        let stk_arr = format!("%stkrec_{}", self.slot_id);
        self.entry_allocas
            .push_str(&format!("  {} = alloca [{} x i64], align 8\n", stk_arr, nwords));
        let p_rc = self.fresh_tmp();
        let p_tag = self.fresh_tmp();
        let p_len = self.fresh_tmp();
        let p_cap = self.fresh_tmp();
        let p_mask = self.fresh_tmp();
        let fields_ptr = self.fresh_tmp();
        let obj = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n  store i64 -2, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 1\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 2\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 3\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 4\n  store i64 0, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 5\n  {} = ptrtoint ptr {} to i64\n",
            p_rc, nwords, stk_arr, p_rc,
            p_tag, nwords, stk_arr, layout.tag, p_tag,
            p_len, nwords, stk_arr, nfields, p_len,
            p_cap, nwords, stk_arr, nfields.max(1), p_cap,
            p_mask, nwords, stk_arr, p_mask,
            fields_ptr, nwords, stk_arr,
            obj, stk_arr
        ));
        (obj, fields_ptr, stk_arr, nwords)
    }

    pub(super) fn emit_flat_pod_load_to_fields_ptr(
        &mut self,
        list_val: &str,
        idx_val: &str,
        fields_ptr: &str,
        nfields: usize,
        is_safe: bool,
    ) {
        if is_safe {
            let base = self.fresh_tmp();
            let data = self.fresh_tmp();
            let elem_ptr = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 {}\n",
                base, list_val, data, base, elem_ptr, nfields, data, idx_val
            ));
            for fi in 0..nfields {
                let sp = self.fresh_tmp();
                let fv = self.fresh_tmp();
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !16\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                    sp, nfields, elem_ptr, fi, fv, sp, dp, fields_ptr, fi, fv, dp
                ));
            }
        } else {
            let chk_l = self.fresh_lbl("fpod_chk");
            let ok_l = self.fresh_lbl("fpod_ok");
            let oob_l = self.fresh_lbl("fpod_oob");
            let end_l = self.fresh_lbl("fpod_end");
            let nz = self.fresh_tmp();
            let base = self.fresh_tmp();
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            let data = self.fresh_tmp();
            let elem_ptr = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 {}\n",
                nz, list_val, nz, chk_l, oob_l,
                chk_l, base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, oob_l,
                ok_l, data, base, elem_ptr, nfields, data, idx_val
            ));
            for fi in 0..nfields {
                let sp = self.fresh_tmp();
                let fv = self.fresh_tmp();
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !16\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                    sp, nfields, elem_ptr, fi, fv, sp, dp, fields_ptr, fi, fv, dp
                ));
            }
            self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, oob_l));
            for fi in 0..nfields {
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 0, ptr {}, align 8, !tbaa !10\n",
                    dp, fields_ptr, fi, dp
                ));
            }
            self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
        }
    }

    pub(super) fn emit_flat_pod_load_heap(
        &mut self,
        list_val: &str,
        idx_val: &str,
        layout: &LlvmRecordLayout,
        is_safe: bool,
    ) -> String {
        let nfields = layout.fields.len();
        let obj = self.fresh_tmp();
        let obj_ptr = self.fresh_tmp();
        let fields_ptr = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
            obj, layout.tag, nfields, obj_ptr, obj, fields_ptr, obj_ptr
        ));
        self.emit_flat_pod_load_to_fields_ptr(list_val, idx_val, &fields_ptr, nfields, is_safe);
        obj
    }

    pub(super) fn emit_flat_pod_field_load(
        &mut self,
        list_val: &str,
        idx_val: &str,
        nfields: usize,
        fidx: usize,
        is_safe: bool,
    ) -> String {
        if is_safe {
            let base = self.fresh_tmp();
            let data = self.fresh_tmp();
            let elem_off = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = mul i64 {}, {}\n",
                base, list_val, data, base, elem_off, idx_val, nfields
            ));
            let widx = if fidx == 0 {
                elem_off
            } else {
                let t = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = add i64 {}, {}\n", t, elem_off, fidx));
                t
            };
            let sp = self.fresh_tmp();
            let fv = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !16\n",
                sp, data, widx, fv, sp
            ));
            fv
        } else {
            self.slot_id += 1;
            let rslot = format!("%fpf_{}", self.slot_id);
            self.entry_allocas
                .push_str(&format!("  {} = alloca i64, align 8\n", rslot));
            let chk_l = self.fresh_lbl("fpf_chk");
            let ok_l = self.fresh_lbl("fpf_ok");
            let oob_l = self.fresh_lbl("fpf_oob");
            let end_l = self.fresh_lbl("fpf_end");
            let nz = self.fresh_tmp();
            let base = self.fresh_tmp();
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            let data = self.fresh_tmp();
            let elem_off = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = mul i64 {}, {}\n",
                nz, list_val, nz, chk_l, oob_l,
                chk_l, base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, oob_l,
                ok_l, data, base, elem_off, idx_val, nfields
            ));
            let widx = if fidx == 0 {
                elem_off
            } else {
                let t = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = add i64 {}, {}\n", t, elem_off, fidx));
                t
            };
            let sp = self.fresh_tmp();
            let fv = self.fresh_tmp();
            let out = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !16\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  store i64 0, ptr {}, align 8\n  br label %{}\n{}:\n  {} = load i64, ptr {}, align 8\n",
                sp, data, widx, fv, sp, fv, rslot, end_l,
                oob_l, rslot, end_l,
                end_l, out, rslot
            ));
            out
        }
    }

    pub(super) fn emit_flat_pod_store_from_fields_ptr(
        &mut self,
        list_val: &str,
        idx_val: &str,
        fields_ptr: &str,
        nfields: usize,
        is_safe: bool,
    ) {
        let base = self.fresh_tmp();
        let data = self.fresh_tmp();
        let elem_ptr = self.fresh_tmp();
        if is_safe {
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 {}\n",
                base, list_val, data, base, elem_ptr, nfields, data, idx_val
            ));
            for fi in 0..nfields {
                let sp = self.fresh_tmp();
                let fv = self.fresh_tmp();
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !16\n",
                    sp, fields_ptr, fi, fv, sp, dp, nfields, elem_ptr, fi, fv, dp
                ));
            }
        } else {
            let ok_l = self.fresh_lbl("fpods_ok");
            let end_l = self.fresh_lbl("fpods_end");
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 {}\n",
                base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, end_l,
                ok_l, data, base, elem_ptr, nfields, data, idx_val
            ));
            for fi in 0..nfields {
                let sp = self.fresh_tmp();
                let fv = self.fresh_tmp();
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !16\n",
                    sp, fields_ptr, fi, fv, sp, dp, nfields, elem_ptr, fi, fv, dp
                ));
            }
            self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
        }
    }

    /// Evaluates a POD record expression directly into `fields_ptr` (`[nfields x i64]`) with ZERO
    /// heap allocation whenever the expression is a `RecordLit`, an `__sret` call, or a flat
    /// `List[PodRecord]` index.
    pub(super) fn emit_eval_pod_into_fields_ptr(
        &mut self,
        expr: &Expr,
        fields_ptr: &str,
        layout: &LlvmRecordLayout,
    ) -> Result<(), String> {
        let nfields = layout.fields.len();
        match &expr.kind {
            ExprKind::RecordLit { fields, .. } => {
                // Zero-initialize any omitted fields defensively, then write provided fields
                let mut written = vec![false; nfields];
                for (fname, fexpr) in fields {
                    if let Some((idx, fl)) = layout
                        .fields
                        .iter()
                        .enumerate()
                        .find(|(_, f)| f.name == *fname)
                    {
                        let field_is_rc = ((layout.rc_mask >> idx) & 1) != 0;
                        let fv = if field_is_rc {
                            let v = self.lower_expr_owned(fexpr, Some(&fl.ty))?;
                            if self.terminated {
                                return Ok(());
                            }
                            v
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(fexpr, &mut temps)?;
                            if self.terminated {
                                return Ok(());
                            }
                            self.flush_temps(&temps);
                            v
                        };
                        let dp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                            dp, fields_ptr, idx, fv, dp
                        ));
                        written[idx] = true;
                    }
                }
                for (idx, w) in written.into_iter().enumerate() {
                    if !w {
                        let dp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 0, ptr {}, align 8, !tbaa !10\n",
                            dp, fields_ptr, idx, dp
                        ));
                    }
                }
                Ok(())
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fname) if self.sret_pod_fns.get(fname).is_some_and(|l| l.tag == layout.tag && l.fields.len() == nfields)) =>
            {
                let ExprKind::Ident(fname) = &callee.kind else {
                    unreachable!()
                };
                let _ = self.emit_direct_call_common(fname, args, DirectCallMode::Sret(fields_ptr))?;
                Ok(())
            }
            ExprKind::Index { target, index }
                if self
                    .flat_pod_record_list_info(&self.infer_expr_type(target))
                    .is_some_and(|l| l.tag == layout.tag && l.fields.len() == nfields) =>
            {
                let mut ttemps = Vec::new();
                let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                if self.terminated {
                    return Ok(());
                }
                self.temp_rc_scopes.push(ttemps);
                let mut itemps = Vec::new();
                let i = self.lower_expr_borrowed(index, &mut itemps)?;
                let ttemps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok(());
                }
                let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                self.emit_flat_pod_load_to_fields_ptr(&t, &i, fields_ptr, nfields, is_safe);
                self.flush_temps(&itemps);
                self.flush_temps(&ttemps);
                Ok(())
            }
            _ => {
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(expr, &mut temps)?;
                if self.terminated {
                    return Ok(());
                }
                let ok_l = self.fresh_lbl("cpod_ok");
                let nil_l = self.fresh_lbl("cpod_nil");
                let end_l = self.fresh_lbl("cpod_end");
                let nz = self.fresh_tmp();
                let obj_p = self.fresh_tmp();
                let src_f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
                    nz, v, nz, ok_l, nil_l, ok_l, obj_p, v, src_f, obj_p
                ));
                for fi in 0..nfields {
                    let sp = self.fresh_tmp();
                    let fv = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                        sp, src_f, fi, fv, sp, dp, fields_ptr, fi, fv, dp
                    ));
                }
                self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, nil_l));
                for fi in 0..nfields {
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 0, ptr {}, align 8, !tbaa !10\n",
                        dp, fields_ptr, fi, dp
                    ));
                }
                self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
                self.flush_temps(&temps);
                Ok(())
            }
        }
    }

    /// Evaluates an `Option[Scalar]` expression into unboxed `(is_some: i1, payload: i64)` with
    /// ZERO heap allocation for `None`, `Some(x)`, and `__opt_unboxed` calls.
    pub(super) fn emit_eval_opt_scalar(&mut self, expr: &Expr) -> Result<(String, String), String> {
        match &expr.kind {
            ExprKind::Ident(s) if s == "None" => Ok(("false".into(), "0".into())),
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(s) if s == "Some") && args.len() == 1 =>
            {
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                if !self.terminated {
                    self.flush_temps(&temps);
                }
                Ok(("true".into(), v))
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fname) if self.opt_unboxed_fns.contains(fname)) =>
            {
                let ExprKind::Ident(fname) = &callee.kind else {
                    unreachable!()
                };
                let opt = self.emit_direct_call_common(fname, args, DirectCallMode::OptUnboxed)?;
                if self.terminated {
                    return Ok(("false".into(), "0".into()));
                }
                let is_some = self.fresh_tmp();
                let payload = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = extractvalue {{ i1, i64 }} {}, 0\n  {} = extractvalue {{ i1, i64 }} {}, 1\n",
                    is_some, opt, payload, opt
                ));
                Ok((is_some, payload))
            }
            _ => {
                let mut temps = Vec::new();
                let obj = self.lower_expr_borrowed(expr, &mut temps)?;
                if self.terminated {
                    return Ok(("false".into(), "0".into()));
                }
                self.slot_id += 1;
                let tslot = format!("%uopt_t_{}", self.slot_id);
                let vslot = format!("%uopt_v_{}", self.slot_id);
                self.entry_allocas.push_str(&format!(
                    "  {} = alloca i1\n  {} = alloca i64\n",
                    tslot, vslot
                ));
                let chk_l = self.fresh_lbl("uopt_chk");
                let some_l = self.fresh_lbl("uopt_some");
                let none_l = self.fresh_lbl("uopt_none");
                let end_l = self.fresh_lbl("uopt_end");
                let nz = self.fresh_tmp();
                let tag = self.fresh_tmp();
                let is_s = self.fresh_tmp();
                let pv = self.fresh_tmp();
                let out_t = self.fresh_tmp();
                let out_v = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = call i64 @taut_rc_get_tag(i64 {})\n  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n  store i1 true, ptr {}\n  store i64 {}, ptr {}\n  br label %{}\n{}:\n  store i1 false, ptr {}\n  store i64 0, ptr {}\n  br label %{}\n{}:\n  {} = load i1, ptr {}\n  {} = load i64, ptr {}\n",
                    nz, obj, nz, chk_l, none_l,
                    chk_l, tag, obj, is_s, tag, TAG_SOME, is_s, some_l, none_l,
                    some_l, pv, obj, tslot, pv, vslot, end_l,
                    none_l, tslot, vslot, end_l,
                    end_l, out_t, tslot, out_v, vslot
                ));
                self.flush_temps(&temps);
                Ok((out_t, out_v))
            }
        }
    }

    pub(super) fn stmts_allow_stack_cstruct(
        stmts: &[Stmt],
        tail: Option<&Expr>,
        name: &str,
    ) -> bool {
        fn expr_ok(e: &Expr, name: &str) -> bool {
            match &e.kind {
                ExprKind::Ident(v) => v != name,
                ExprKind::Field { target, .. } => {
                    if matches!(&target.kind, ExprKind::Ident(v) if v == name) {
                        true
                    } else {
                        expr_ok(target, name)
                    }
                }
                ExprKind::Binary { left, right, .. } => expr_ok(left, name) && expr_ok(right, name),
                ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => expr_ok(expr, name),
                ExprKind::Call { callee, args } => {
                    let is_method_on_name = matches!(
                        &callee.kind,
                        ExprKind::Field { target, .. } if matches!(&target.kind, ExprKind::Ident(v) if v == name)
                    );
                    !is_method_on_name
                        && expr_ok(callee, name)
                        && args.iter().all(|a| expr_ok(&a.value, name))
                }
                ExprKind::Index { target, index } => expr_ok(target, name) && expr_ok(index, name),
                ExprKind::List(xs) => xs.iter().all(|x| expr_ok(x, name)),
                ExprKind::RecordLit { fields, .. } => fields.iter().all(|(_, f)| expr_ok(f, name)),
                ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                    LlvmFnGen::stmts_allow_stack_cstruct(&b.stmts, b.tail.as_deref(), name)
                }
                ExprKind::If { cond, then_block, else_branch } => {
                    expr_ok(cond, name)
                        && LlvmFnGen::stmts_allow_stack_cstruct(&then_block.stmts, then_block.tail.as_deref(), name)
                        && else_branch.as_deref().is_none_or(|eb| expr_ok(eb, name))
                }
                ExprKind::Match { scrutinee, arms } => {
                    expr_ok(scrutinee, name) && arms.iter().all(|a| expr_ok(&a.body, name))
                }
                _ => true,
            }
        }
        for s in stmts {
            match s {
                Stmt::Let { value, .. } => {
                    if !expr_ok(value, name) {
                        return false;
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    let target_ok = match &target.kind {
                        ExprKind::Field { target: obj, .. }
                            if matches!(&obj.kind, ExprKind::Ident(v) if v == name) =>
                        {
                            true
                        }
                        _ => expr_ok(target, name),
                    };
                    if !target_ok || !expr_ok(value, name) {
                        return false;
                    }
                }
                Stmt::Expr { expr, .. } => {
                    if !expr_ok(expr, name) {
                        return false;
                    }
                }
                Stmt::Return { value: Some(v), .. } => {
                    if !expr_ok(v, name) {
                        return false;
                    }
                }
                Stmt::While { cond, body, .. } => {
                    if !expr_ok(cond, name)
                        || !Self::stmts_allow_stack_cstruct(&body.stmts, body.tail.as_deref(), name)
                    {
                        return false;
                    }
                }
                Stmt::For { iter, body, .. } => {
                    if !expr_ok(iter, name)
                        || !Self::stmts_allow_stack_cstruct(&body.stmts, body.tail.as_deref(), name)
                    {
                        return false;
                    }
                }
                Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                    if !Self::stmts_allow_stack_cstruct(&body.stmts, body.tail.as_deref(), name) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        tail.is_none_or(|t| expr_ok(t, name))
    }

    fn block_rebinds_whole_var(blk: &Block, name: &str) -> bool {
        fn expr_rebinds(e: &Expr, name: &str) -> bool {
            match &e.kind {
                ExprKind::Block(b) | ExprKind::Unsafe(b) => LlvmFnGen::block_rebinds_whole_var(b, name),
                ExprKind::If { cond, then_block, else_branch } => {
                    expr_rebinds(cond, name)
                        || LlvmFnGen::block_rebinds_whole_var(then_block, name)
                        || else_branch.as_deref().is_some_and(|eb| expr_rebinds(eb, name))
                }
                ExprKind::Match { scrutinee, arms } => {
                    expr_rebinds(scrutinee, name)
                        || arms.iter().any(|a| expr_rebinds(&a.body, name))
                }
                _ => false,
            }
        }
        for s in &blk.stmts {
            match s {
                Stmt::Assign { target, .. } => {
                    if matches!(&target.kind, ExprKind::Ident(v) if v == name) {
                        return true;
                    }
                }
                Stmt::While { cond, body, .. } => {
                    if expr_rebinds(cond, name) || Self::block_rebinds_whole_var(body, name) {
                        return true;
                    }
                }
                Stmt::For { body, .. } | Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                    if Self::block_rebinds_whole_var(body, name) {
                        return true;
                    }
                }
                Stmt::Expr { expr, .. } | Stmt::Let { value: expr, .. } => {
                    if expr_rebinds(expr, name) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        blk.tail.as_deref().is_some_and(|t| expr_rebinds(t, name))
    }

    /// Finds the first top-level statement index in `blk` that mutates `name` via index write or
    /// forwarding `name` as an `inout` argument (skipping leading pure `let`s and early-return guards),
    /// returning `Some(idx)` only when the function body actually mutates `name` (`>= 1` loop or write).
    fn first_inout_list_mutation_stmt(
        blk: &Block,
        name: &str,
        fn_metas: &BTreeMap<String, LlvmFnMeta>,
    ) -> Option<usize> {
        fn expr_mutates(e: &Expr, name: &str, fn_metas: &BTreeMap<String, LlvmFnMeta>) -> bool {
            match &e.kind {
                ExprKind::Call { callee, args } => {
                    if let ExprKind::Ident(g) = &callee.kind {
                        if let Some(meta) = fn_metas.get(g) {
                            for (i, a) in args.iter().enumerate() {
                                if meta.params_inout.get(i).copied().unwrap_or(false)
                                    && matches!(&a.value.kind, ExprKind::Ident(v) if v == name)
                                {
                                    return true;
                                }
                            }
                        }
                    }
                    expr_mutates(callee, name, fn_metas)
                        || args.iter().any(|a| expr_mutates(&a.value, name, fn_metas))
                }
                ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                    b.stmts.iter().any(|s| stmt_mutates(s, name, fn_metas))
                        || b.tail.as_deref().is_some_and(|t| expr_mutates(t, name, fn_metas))
                }
                ExprKind::If { cond, then_block, else_branch } => {
                    expr_mutates(cond, name, fn_metas)
                        || then_block.stmts.iter().any(|s| stmt_mutates(s, name, fn_metas))
                        || then_block.tail.as_deref().is_some_and(|t| expr_mutates(t, name, fn_metas))
                        || else_branch.as_deref().is_some_and(|eb| expr_mutates(eb, name, fn_metas))
                }
                ExprKind::Match { scrutinee, arms } => {
                    expr_mutates(scrutinee, name, fn_metas)
                        || arms.iter().any(|a| expr_mutates(&a.body, name, fn_metas))
                }
                _ => false,
            }
        }
        fn stmt_mutates(s: &Stmt, name: &str, fn_metas: &BTreeMap<String, LlvmFnMeta>) -> bool {
            match s {
                Stmt::Assign { target, value, .. } => {
                    if let ExprKind::Index { target: lt, .. } = &target.kind {
                        if matches!(&lt.kind, ExprKind::Ident(v) if v == name) {
                            return true;
                        }
                    }
                    expr_mutates(value, name, fn_metas)
                }
                Stmt::While { cond, body, .. } => {
                    expr_mutates(cond, name, fn_metas)
                        || body.stmts.iter().any(|st| stmt_mutates(st, name, fn_metas))
                        || body.tail.as_deref().is_some_and(|t| expr_mutates(t, name, fn_metas))
                }
                Stmt::For { body, .. } | Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                    body.stmts.iter().any(|st| stmt_mutates(st, name, fn_metas))
                        || body.tail.as_deref().is_some_and(|t| expr_mutates(t, name, fn_metas))
                }
                Stmt::Expr { expr, .. } | Stmt::Let { value: expr, .. } => {
                    expr_mutates(expr, name, fn_metas)
                }
                Stmt::Return { value: Some(e), .. } => expr_mutates(e, name, fn_metas),
                _ => false,
            }
        }
        for (idx, s) in blk.stmts.iter().enumerate() {
            if stmt_mutates(s, name, fn_metas) {
                return Some(idx);
            }
        }
        None
    }

    pub(super) fn emit_assume_unique_for_var(&mut self, vname: &str, cur_val: &str) {
        if !self.fresh_heap_unique_vars.contains(vname)
            || self.stack_promoted_locals.contains(vname)
        {
            return;
        }
        let Some(vty) = self.var_types.get(vname).cloned() else {
            return;
        };
        if !self.type_is_rc(&vty) {
            return;
        }
        self.code
            .push_str(&format!("  call void @__tn_assume_unique(i64 {})\n", cur_val));
        let base = resolve_alias_ty(&vty, self.alias_bases);
        if let TypeExpr::Named { name: rname, .. } = base {
            if let Some(layout) = self.records.get(&rname).cloned() {
                if layout.c_layout.is_none() {
                    for (fidx, fl) in layout.fields.iter().enumerate() {
                        if self.type_is_rc(&fl.ty)
                            && self
                                .always_unique_fields
                                .contains(&(vname.to_string(), fl.name.clone()))
                        {
                            let fv = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n  call void @__tn_assume_unique(i64 {})\n",
                                fv, cur_val, fidx, fv
                            ));
                        }
                    }
                }
            }
        }
    }

    pub(super) fn emit_direct_call_common(
        &mut self,
        fname: &str,
        args: &[CallArg],
        mode: DirectCallMode<'_>,
    ) -> Result<String, String> {
        let meta = self.fn_metas.get(fname).cloned();
        let mut avals = Vec::new();
        let mut writebacks: Vec<(String, String)> = Vec::new();
        let mut field_writebacks: Vec<(String, usize, String)> = Vec::new();
        if let DirectCallMode::Sret(out_ptr) = mode {
            avals.push(format!("ptr {}", out_ptr));
        }
        let tscope = self.temp_rc_scopes.len();
        self.temp_rc_scopes.push(Vec::new());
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
            } else if matches!(&a.value.kind, ExprKind::List(es) if es.is_empty()) && pty.is_some()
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
        let ret_tmp = match mode {
            DirectCallMode::Sret(_) => {
                self.code.push_str(&format!(
                    "  call void @{}({})\n",
                    llvm_sret_symbol(fname),
                    avals.join(", ")
                ));
                "0".into()
            }
            DirectCallMode::OptUnboxed => {
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call {{ i1, i64 }} @{}({})\n",
                    res,
                    llvm_opt_unboxed_symbol(fname),
                    avals.join(", ")
                ));
                res
            }
        };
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
        Ok(ret_tmp)
    }

    pub(super) fn simd_elem_info(&self, ty: &TypeExpr) -> Option<(&'static str, usize, i64)> {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => match name.as_str() {
                "Float64x4" => Some(("<4 x double>", 32, 18)),
                "Float32x8" => Some(("<8 x float>", 32, 18)),
                "Int64x4" => Some(("<4 x i64>", 32, 18)),
                "Float32x4" => Some(("<4 x float>", 16, 17)),
                "Float16x8" => Some(("<8 x half>", 16, 17)),
                "Int32x4" => Some(("<4 x i32>", 16, 17)),
                "UInt8x16" => Some(("<16 x i8>", 16, 17)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Zero-alloc direct 16-byte SIMD comparison bitmask on `Text` or `Bytes` (`pred`: "eq", "ult", "ugt").
    fn emit_simd_bytes_cmp_mask16(
        &mut self,
        buf: &str,
        off: &str,
        target: &str,
        pred: &str,
    ) -> String {
        self.slot_id += 1;
        let rslot = format!("%sbmask_{}", self.slot_id);
        self.entry_allocas
            .push_str(&format!("  {} = alloca i64, align 8\n", rslot));
        let chk_l = self.fresh_lbl("sbmask_chk");
        let ok_l = self.fresh_lbl("sbmask_ok");
        let oob_l = self.fresh_lbl("sbmask_oob");
        let end_l = self.fresh_lbl("sbmask_end");
        let nz = self.fresh_tmp();
        let ge0 = self.fresh_tmp();
        let pre_ok = self.fresh_tmp();
        let base = self.fresh_tmp();
        let lp = self.fresh_tmp();
        let len_v = self.fresh_tmp();
        let end_off = self.fresh_tmp();
        let in_b = self.fresh_tmp();
        let data = self.fresh_tmp();
        let ep = self.fresh_tmp();
        let vec = self.fresh_tmp();
        let t8 = self.fresh_tmp();
        let s0 = self.fresh_tmp();
        let splat = self.fresh_tmp();
        let cmp = self.fresh_tmp();
        let m16 = self.fresh_tmp();
        let m64 = self.fresh_tmp();
        let out = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = icmp ne i64 {}, 0\n  {} = icmp sge i64 {}, 0\n  {} = and i1 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = add i64 {}, 16\n  {} = icmp ule i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i8, ptr {}, i64 {}\n  {} = load <16 x i8>, ptr {}, align 1, !tbaa !16\n  {} = trunc i64 {} to i8\n  {} = insertelement <16 x i8> undef, i8 {}, i32 0\n  {} = shufflevector <16 x i8> {}, <16 x i8> undef, <16 x i32> zeroinitializer\n  {} = icmp {} <16 x i8> {}, {}\n  {} = bitcast <16 x i1> {} to i16\n  {} = zext i16 {} to i64\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  store i64 0, ptr {}, align 8\n  br label %{}\n{}:\n  {} = load i64, ptr {}, align 8\n",
            nz, buf, ge0, off, pre_ok, nz, ge0, pre_ok, chk_l, oob_l,
            chk_l, base, buf, lp, base, len_v, lp, end_off, off, in_b, end_off, len_v, in_b, ok_l, oob_l,
            ok_l, data, base, ep, data, off, vec, ep, t8, target, s0, t8, splat, s0, cmp, pred, vec, splat, m16, cmp, m64, m16, m64, rslot, end_l,
            oob_l, rslot, end_l,
            end_l, out, rslot
        ));
        out
    }

    /// Loads `lanes` contiguous elements of size `elem_bytes` from a Taut `Text`/`Bytes`/`List`
    /// starting at element index `off` directly into an LLVM vector SSA register (`vec_ty`),
    /// with a zero-overhead full-vector fast path and safe zero-padded partial/OOB fallback.
    fn emit_simd_mem_load_reg(
        &mut self,
        buf: &str,
        off: &str,
        vec_ty: &str,
        lanes: usize,
        elem_bytes: usize,
        align: usize,
    ) -> String {
        self.slot_id += 1;
        let rslot = format!("%sload_{}", self.slot_id);
        self.entry_allocas
            .push_str(&format!("  {} = alloca {}, align {}\n", rslot, vec_ty, align.max(8)));
        let chk_l = self.fresh_lbl("sload_chk");
        let full_l = self.fresh_lbl("sload_full");
        let tail_chk_l = self.fresh_lbl("sload_tchk");
        let tail_l = self.fresh_lbl("sload_tail");
        let oob_l = self.fresh_lbl("sload_oob");
        let end_l = self.fresh_lbl("sload_end");
        let nz = self.fresh_tmp();
        let ge0 = self.fresh_tmp();
        let pre_ok = self.fresh_tmp();
        let base = self.fresh_tmp();
        let lp = self.fresh_tmp();
        let len_v = self.fresh_tmp();
        let end_off = self.fresh_tmp();
        let full_ok = self.fresh_tmp();
        let data = self.fresh_tmp();
        let boff = self.fresh_tmp();
        let ep = self.fresh_tmp();
        let fv = self.fresh_tmp();
        let has_tail = self.fresh_tmp();
        let avail = self.fresh_tmp();
        let abytes = self.fresh_tmp();
        let tdata = self.fresh_tmp();
        let tboff = self.fresh_tmp();
        let tep = self.fresh_tmp();
        let out = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = icmp ne i64 {}, 0\n  {} = icmp sge i64 {}, 0\n  {} = and i1 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = add i64 {}, {}\n  {} = icmp ule i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = mul i64 {}, {}\n  {} = getelementptr inbounds i8, ptr {}, i64 {}\n  {} = load {}, ptr {}, align {}\n  store {} {}, ptr {}, align {}\n  br label %{}\n{}:\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  store {} zeroinitializer, ptr {}, align {}\n  {} = sub i64 {}, {}\n  {} = mul i64 {}, {}\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = mul i64 {}, {}\n  {} = getelementptr inbounds i8, ptr {}, i64 {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n  br label %{}\n{}:\n  store {} zeroinitializer, ptr {}, align {}\n  br label %{}\n{}:\n  {} = load {}, ptr {}, align {}\n",
            nz, buf, ge0, off, pre_ok, nz, ge0, pre_ok, chk_l, oob_l,
            chk_l, base, buf, lp, base, len_v, lp, end_off, off, lanes, full_ok, end_off, len_v, full_ok, full_l, tail_chk_l,
            full_l, data, base, boff, off, elem_bytes, ep, data, boff, fv, vec_ty, ep, align, vec_ty, fv, rslot, align.max(8), end_l,
            tail_chk_l, has_tail, off, len_v, has_tail, tail_l, oob_l,
            tail_l, vec_ty, rslot, align.max(8), avail, len_v, off, abytes, avail, elem_bytes, tdata, base, tboff, off, elem_bytes, tep, tdata, tboff, rslot, tep, abytes, end_l,
            oob_l, vec_ty, rslot, align.max(8), end_l,
            end_l, out, vec_ty, rslot, align.max(8)
        ));
        out
    }

    fn emit_simd_float_binop_reg(
        &mut self,
        va: &str,
        vb: &str,
        op_expr: &Expr,
        vec_ty: &str,
        intrinsic_suffix: &str,
        temps: &mut Vec<String>,
    ) -> Result<String, String> {
        let op_const = match &op_expr.kind {
            ExprKind::Int(n) => Some(*n),
            _ => None,
        };
        let res = self.fresh_tmp();
        match op_const {
            Some(0) => self.code.push_str(&format!("  {} = fadd {} {}, {}\n", res, vec_ty, va, vb)),
            Some(1) => self.code.push_str(&format!("  {} = fsub {} {}, {}\n", res, vec_ty, va, vb)),
            Some(2) => self.code.push_str(&format!("  {} = fmul {} {}, {}\n", res, vec_ty, va, vb)),
            Some(3) => self.code.push_str(&format!("  {} = fdiv {} {}, {}\n", res, vec_ty, va, vb)),
            Some(4) => self.code.push_str(&format!(
                "  {} = call {} @llvm.minnum.{}({} {}, {} {})\n",
                res, vec_ty, intrinsic_suffix, vec_ty, va, vec_ty, vb
            )),
            Some(_) => self.code.push_str(&format!(
                "  {} = call {} @llvm.maxnum.{}({} {}, {} {})\n",
                res, vec_ty, intrinsic_suffix, vec_ty, va, vec_ty, vb
            )),
            None => {
                let opv = self.lower_expr_borrowed(op_expr, temps)?;
                let r0 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let r2 = self.fresh_tmp();
                let r3 = self.fresh_tmp();
                let r4 = self.fresh_tmp();
                let r5 = self.fresh_tmp();
                let c0 = self.fresh_tmp();
                let c1 = self.fresh_tmp();
                let c2 = self.fresh_tmp();
                let c3 = self.fresh_tmp();
                let c4 = self.fresh_tmp();
                let s1 = self.fresh_tmp();
                let s2 = self.fresh_tmp();
                let s3 = self.fresh_tmp();
                let s4 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fadd {} {}, {}\n  {} = fsub {} {}, {}\n  {} = fmul {} {}, {}\n  {} = fdiv {} {}, {}\n  {} = call {} @llvm.minnum.{}({} {}, {} {})\n  {} = call {} @llvm.maxnum.{}({} {}, {} {})\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = icmp eq i64 {}, 2\n  {} = icmp eq i64 {}, 3\n  {} = icmp eq i64 {}, 4\n  {} = select i1 {}, {} {}, {} {}\n  {} = select i1 {}, {} {}, {} {}\n  {} = select i1 {}, {} {}, {} {}\n  {} = select i1 {}, {} {}, {} {}\n  {} = select i1 {}, {} {}, {} {}\n",
                    r0, vec_ty, va, vb, r1, vec_ty, va, vb, r2, vec_ty, va, vb, r3, vec_ty, va, vb,
                    r4, vec_ty, intrinsic_suffix, vec_ty, va, vec_ty, vb,
                    r5, vec_ty, intrinsic_suffix, vec_ty, va, vec_ty, vb,
                    c0, opv, c1, opv, c2, opv, c3, opv, c4, opv,
                    s1, c4, vec_ty, r4, vec_ty, r5,
                    s2, c3, vec_ty, r3, vec_ty, s1,
                    s3, c2, vec_ty, r2, vec_ty, s2,
                    s4, c1, vec_ty, r1, vec_ty, s3,
                    res, c0, vec_ty, r0, vec_ty, s4
                ));
            }
        }
        Ok(res)
    }

    fn emit_simd_select_reg(&mut self, mask: &str, va: &str, vb: &str, vec_ty: &str, lanes: usize) -> String {
        let mt = self.fresh_tmp();
        let mv = self.fresh_tmp();
        let res = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = trunc i64 {} to i{}\n  {} = bitcast i{} {} to <{} x i1>\n  {} = select <{} x i1> {}, {} {}, {} {}\n",
            mt, mask, lanes, mv, lanes, mt, lanes, res, lanes, mv, vec_ty, va, vec_ty, vb
        ));
        res
    }

    /// Evaluates a SIMD vector expression directly into an LLVM vector SSA register (`<4 x double>`, etc.)
    /// without intermediate heap boxing:
    /// - `a[j]` on a flat `List[SimdVec]` emits a direct contiguous vector `load` (`!tbaa !10`)!
    /// - `simd_*_new(...)` / `simd_*_splat(...)` constructs the vector directly in registers!
    pub(super) fn lower_simd_vec_reg(
        &mut self,
        expr: &Expr,
        vec_ty: &str,
        elem_bytes: usize,
        temps: &mut Vec<String>,
    ) -> Result<String, String> {
        // Fast path 1: contiguous unboxed vector load from flat `List[SimdVec]`
        if let ExprKind::Index { target, index } = &expr.kind {
            let tty = self.infer_expr_type(target);
            if let Some((f_vty, f_bytes, _)) = self.flat_simd_list_info(&tty) {
                if f_vty == vec_ty && f_bytes == elem_bytes {
                    let t = self.lower_expr_borrowed(target, temps)?;
                    let idx = self.lower_expr_borrowed(index, temps)?;
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    if is_safe {
                        let base = self.fresh_tmp();
                        let data = self.fresh_tmp();
                        let ep = self.fresh_tmp();
                        let v = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  {} = load {}, ptr {}, align 16, !tbaa !16\n",
                            base, t, data, base, ep, vec_ty, data, idx, v, vec_ty, ep
                        ));
                        return Ok(v);
                    } else {
                        let res_slot = format!("%fsimd_{}", { self.slot_id += 1; self.slot_id });
                        self.entry_allocas
                            .push_str(&format!("  {} = alloca {}, align 16\n", res_slot, vec_ty));
                        let ok_l = self.fresh_lbl("fsimd_ok");
                        let oob_l = self.fresh_lbl("fsimd_oob");
                        let end_l = self.fresh_lbl("fsimd_end");
                        let nz = self.fresh_tmp();
                        let base = self.fresh_tmp();
                        let lp = self.fresh_tmp();
                        let len_v = self.fresh_tmp();
                        let in_b = self.fresh_tmp();
                        let ok_all = self.fresh_tmp();
                        let data = self.fresh_tmp();
                        let ep = self.fresh_tmp();
                        let lv = self.fresh_tmp();
                        let out = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}_chk, label %{}\n{}_chk:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  {} = and i1 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  {} = load {}, ptr {}, align 16, !tbaa !16\n  store {} {}, ptr {}, align 16\n  br label %{}\n{}:\n  store {} zeroinitializer, ptr {}, align 16\n  br label %{}\n{}:\n  {} = load {}, ptr {}, align 16\n",
                            nz, t, nz, ok_l, oob_l,
                            ok_l, base, t, lp, base, len_v, lp, in_b, idx, len_v, ok_all, nz, in_b, ok_all, ok_l, oob_l,
                            ok_l, data, base, ep, vec_ty, data, idx, lv, vec_ty, ep, vec_ty, lv, res_slot, end_l,
                            oob_l, vec_ty, res_slot, end_l,
                            end_l, out, vec_ty, res_slot
                        ));
                        return Ok(out);
                    }
                }
            }
        }
        // Fast path 2: construct SIMD vector directly in registers (zero heap allocation!)
        if let ExprKind::Call { callee, args } = &expr.kind {
            if let ExprKind::Ident(fname) = &callee.kind {
                match (fname.as_str(), vec_ty) {
                    ("simd_f64x4_new", "<4 x double>") if args.len() == 4 => {
                        let mut ds = Vec::new();
                        for a in args {
                            let raw = self.lower_expr_borrowed(&a.value, temps)?;
                            let d = self.fresh_tmp();
                            self.code.push_str(&format!("  {} = bitcast i64 {} to double\n", d, raw));
                            ds.push(d);
                        }
                        let v0 = self.fresh_tmp();
                        let v1 = self.fresh_tmp();
                        let v2 = self.fresh_tmp();
                        let v3 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x double> undef, double {}, i32 0\n  {} = insertelement <4 x double> {}, double {}, i32 1\n  {} = insertelement <4 x double> {}, double {}, i32 2\n  {} = insertelement <4 x double> {}, double {}, i32 3\n",
                            v0, ds[0], v1, v0, ds[1], v2, v1, ds[2], v3, v2, ds[3]
                        ));
                        return Ok(v3);
                    }
                    ("simd_f64x4_splat", "<4 x double>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let d = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = bitcast i64 {} to double\n  {} = insertelement <4 x double> undef, double {}, i32 0\n  {} = shufflevector <4 x double> {}, <4 x double> undef, <4 x i32> zeroinitializer\n",
                            d, raw, v0, d, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_f32x4_new", "<4 x float>") if args.len() == 4 => {
                        let mut fs = Vec::new();
                        for a in args {
                            let raw = self.lower_expr_borrowed(&a.value, temps)?;
                            let t = self.fresh_tmp();
                            let f = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                                t, raw, f, t
                            ));
                            fs.push(f);
                        }
                        let v0 = self.fresh_tmp();
                        let v1 = self.fresh_tmp();
                        let v2 = self.fresh_tmp();
                        let v3 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x float> undef, float {}, i32 0\n  {} = insertelement <4 x float> {}, float {}, i32 1\n  {} = insertelement <4 x float> {}, float {}, i32 2\n  {} = insertelement <4 x float> {}, float {}, i32 3\n",
                            v0, fs[0], v1, v0, fs[1], v2, v1, fs[2], v3, v2, fs[3]
                        ));
                        return Ok(v3);
                    }
                    ("simd_f32x4_splat", "<4 x float>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let t = self.fresh_tmp();
                        let f = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = insertelement <4 x float> undef, float {}, i32 0\n  {} = shufflevector <4 x float> {}, <4 x float> undef, <4 x i32> zeroinitializer\n",
                            t, raw, f, t, v0, f, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_i64x4_new", "<4 x i64>") if args.len() == 4 => {
                        let mut vs = Vec::new();
                        for a in args {
                            vs.push(self.lower_expr_borrowed(&a.value, temps)?);
                        }
                        let v0 = self.fresh_tmp();
                        let v1 = self.fresh_tmp();
                        let v2 = self.fresh_tmp();
                        let v3 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x i64> undef, i64 {}, i32 0\n  {} = insertelement <4 x i64> {}, i64 {}, i32 1\n  {} = insertelement <4 x i64> {}, i64 {}, i32 2\n  {} = insertelement <4 x i64> {}, i64 {}, i32 3\n",
                            v0, vs[0], v1, v0, vs[1], v2, v1, vs[2], v3, v2, vs[3]
                        ));
                        return Ok(v3);
                    }
                    ("simd_i64x4_splat", "<4 x i64>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x i64> undef, i64 {}, i32 0\n  {} = shufflevector <4 x i64> {}, <4 x i64> undef, <4 x i32> zeroinitializer\n",
                            v0, raw, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_i32x4_new", "<4 x i32>") if args.len() == 4 => {
                        let mut vs = Vec::new();
                        for a in args {
                            let raw = self.lower_expr_borrowed(&a.value, temps)?;
                            let t = self.fresh_tmp();
                            self.code.push_str(&format!("  {} = trunc i64 {} to i32\n", t, raw));
                            vs.push(t);
                        }
                        let v0 = self.fresh_tmp();
                        let v1 = self.fresh_tmp();
                        let v2 = self.fresh_tmp();
                        let v3 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x i32> undef, i32 {}, i32 0\n  {} = insertelement <4 x i32> {}, i32 {}, i32 1\n  {} = insertelement <4 x i32> {}, i32 {}, i32 2\n  {} = insertelement <4 x i32> {}, i32 {}, i32 3\n",
                            v0, vs[0], v1, v0, vs[1], v2, v1, vs[2], v3, v2, vs[3]
                        ));
                        return Ok(v3);
                    }
                    ("simd_i32x4_splat", "<4 x i32>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let t = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i32\n  {} = insertelement <4 x i32> undef, i32 {}, i32 0\n  {} = shufflevector <4 x i32> {}, <4 x i32> undef, <4 x i32> zeroinitializer\n",
                            t, raw, v0, t, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_u8x16_splat", "<16 x i8>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let t = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i8\n  {} = insertelement <16 x i8> undef, i8 {}, i32 0\n  {} = shufflevector <16 x i8> {}, <16 x i8> undef, <16 x i32> zeroinitializer\n",
                            t, raw, v0, t, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_u8x16_load_bytes", "<16 x i8>") if args.len() == 2 => {
                        let buf = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let off = self.lower_expr_borrowed(&args[1].value, temps)?;
                        return Ok(self.emit_simd_mem_load_reg(&buf, &off, "<16 x i8>", 16, 1, 1));
                    }
                    ("simd_f32x4_load", "<4 x float>") if args.len() == 2 => {
                        let xs = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let off = self.lower_expr_borrowed(&args[1].value, temps)?;
                        return Ok(self.emit_simd_mem_load_reg(&xs, &off, "<4 x float>", 4, 4, 4));
                    }
                    ("simd_f64x4_load", "<4 x double>") if args.len() == 2 => {
                        let xs = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let off = self.lower_expr_borrowed(&args[1].value, temps)?;
                        return Ok(self.emit_simd_mem_load_reg(&xs, &off, "<4 x double>", 4, 8, 8));
                    }
                    ("simd_f32x8_splat", "<8 x float>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let t = self.fresh_tmp();
                        let f = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = insertelement <8 x float> undef, float {}, i32 0\n  {} = shufflevector <8 x float> {}, <8 x float> undef, <8 x i32> zeroinitializer\n",
                            t, raw, f, t, v0, f, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_f32x8_from_halves", "<8 x float>") if args.len() == 2 => {
                        let vlo = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, temps)?;
                        let vhi = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, temps)?;
                        let v8 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = shufflevector <4 x float> {}, <4 x float> {}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n",
                            v8, vlo, vhi
                        ));
                        return Ok(v8);
                    }
                    ("simd_f32x8_load", "<8 x float>") if args.len() == 2 => {
                        let xs = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let off = self.lower_expr_borrowed(&args[1].value, temps)?;
                        return Ok(self.emit_simd_mem_load_reg(&xs, &off, "<8 x float>", 8, 4, 4));
                    }
                    ("simd_f32x4_binop", "<4 x float>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, temps)?;
                        return self.emit_simd_float_binop_reg(&va, &vb, &args[2].value, "<4 x float>", "v4f32", temps);
                    }
                    ("simd_f64x4_binop", "<4 x double>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, temps)?;
                        return self.emit_simd_float_binop_reg(&va, &vb, &args[2].value, "<4 x double>", "v4f64", temps);
                    }
                    ("simd_f32x8_binop", "<8 x float>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<8 x float>", 32, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<8 x float>", 32, temps)?;
                        return self.emit_simd_float_binop_reg(&va, &vb, &args[2].value, "<8 x float>", "v8f32", temps);
                    }
                    ("simd_f32x4_fma", "<4 x float>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, temps)?;
                        let vc = self.lower_simd_vec_reg(&args[2].value, "<4 x float>", 16, temps)?;
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call <4 x float> @llvm.fma.v4f32(<4 x float> {}, <4 x float> {}, <4 x float> {})\n",
                            res, va, vb, vc
                        ));
                        return Ok(res);
                    }
                    ("simd_f64x4_fma", "<4 x double>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, temps)?;
                        let vc = self.lower_simd_vec_reg(&args[2].value, "<4 x double>", 32, temps)?;
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call <4 x double> @llvm.fma.v4f64(<4 x double> {}, <4 x double> {}, <4 x double> {})\n",
                            res, va, vb, vc
                        ));
                        return Ok(res);
                    }
                    ("simd_f32x8_fma", "<8 x float>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<8 x float>", 32, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<8 x float>", 32, temps)?;
                        let vc = self.lower_simd_vec_reg(&args[2].value, "<8 x float>", 32, temps)?;
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call <8 x float> @llvm.fma.v8f32(<8 x float> {}, <8 x float> {}, <8 x float> {})\n",
                            res, va, vb, vc
                        ));
                        return Ok(res);
                    }
                    ("simd_f32x4_select", "<4 x float>") if args.len() == 3 => {
                        let m = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let va = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[2].value, "<4 x float>", 16, temps)?;
                        return Ok(self.emit_simd_select_reg(&m, &va, &vb, "<4 x float>", 4));
                    }
                    ("simd_f64x4_select", "<4 x double>") if args.len() == 3 => {
                        let m = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let va = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[2].value, "<4 x double>", 32, temps)?;
                        return Ok(self.emit_simd_select_reg(&m, &va, &vb, "<4 x double>", 4));
                    }
                    ("simd_f32x8_select", "<8 x float>") if args.len() == 3 => {
                        let m = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let va = self.lower_simd_vec_reg(&args[1].value, "<8 x float>", 32, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[2].value, "<8 x float>", 32, temps)?;
                        return Ok(self.emit_simd_select_reg(&m, &va, &vb, "<8 x float>", 8));
                    }
                    ("simd_i32x4_binop", "<4 x i32>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<4 x i32>", 16, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x i32>", 16, temps)?;
                        if let ExprKind::Int(op) = &args[2].value.kind {
                            let res = self.fresh_tmp();
                            let ins = match op { 0 => "add", 1 => "sub", _ => "mul" };
                            self.code.push_str(&format!("  {} = {} <4 x i32> {}, {}\n", res, ins, va, vb));
                            return Ok(res);
                        }
                    }
                    ("simd_i64x4_binop", "<4 x i64>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<4 x i64>", 32, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x i64>", 32, temps)?;
                        if let ExprKind::Int(op) = &args[2].value.kind {
                            let res = self.fresh_tmp();
                            let ins = match op { 0 => "add", 1 => "sub", _ => "mul" };
                            self.code.push_str(&format!("  {} = {} <4 x i64> {}, {}\n", res, ins, va, vb));
                            return Ok(res);
                        }
                    }
                    ("simd_u8x16_binop", "<16 x i8>") if args.len() == 3 => {
                        let va = self.lower_simd_vec_reg(&args[0].value, "<16 x i8>", 16, temps)?;
                        let vb = self.lower_simd_vec_reg(&args[1].value, "<16 x i8>", 16, temps)?;
                        if let ExprKind::Int(op) = &args[2].value.kind {
                            let res = self.fresh_tmp();
                            let ins = match op { 0 => "add", 1 => "sub", _ => "xor" };
                            self.code.push_str(&format!("  {} = {} <16 x i8> {}, {}\n", res, ins, va, vb));
                            return Ok(res);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Fallback: load vector from boxed SIMD handle
        let vh = self.lower_expr_borrowed(expr, temps)?;
        let di = self.fresh_tmp();
        let dp = self.fresh_tmp();
        let v = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  {} = load {}, ptr {}, align 8\n",
            di, vh, dp, di, v, vec_ty, dp
        ));
        Ok(v)
    }

    /// Native LLVM SIMD Vector IR emitter (`<4 x float>`, `<4 x double>`, `<4 x i32>`, `<4 x i64>`, `<16 x i8>`).
    pub(super) fn try_emit_simd_builtin(
        &mut self,
        fname: &str,
        args: &[CallArg],
        expected_ty: Option<&TypeExpr>,
    ) -> Result<Option<String>, String> {
        if !fname.starts_with("simd_") {
            return Ok(None);
        }
        let mut temps = Vec::new();
        let alloc_vec = |cg: &mut Self, bytes: usize| -> (String, String) {
            let obj = cg.fresh_tmp();
            let di = cg.fresh_tmp();
            let dp = cg.fresh_tmp();
            cg.code.push_str(&format!(
                "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n",
                obj, bytes, di, obj, dp, di
            ));
            (obj, dp)
        };

        let out = match fname {
            "simd_f32x4_new" if args.len() == 4 => {
                let mut fs = Vec::new();
                for a in args {
                    let raw = self.lower_expr_borrowed(&a.value, &mut temps)?;
                    let t = self.fresh_tmp();
                    let f = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                        t, raw, f, t
                    ));
                    fs.push(f);
                }
                let (obj, dp) = alloc_vec(self, 16);
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x float> undef, float {}, i32 0\n  {} = insertelement <4 x float> {}, float {}, i32 1\n  {} = insertelement <4 x float> {}, float {}, i32 2\n  {} = insertelement <4 x float> {}, float {}, i32 3\n  store <4 x float> {}, ptr {}, align 8\n",
                    v0, fs[0], v1, v0, fs[1], v2, v1, fs[2], v3, v2, fs[3], v3, dp
                ));
                obj
            }
            "simd_f32x4_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = insertelement <4 x float> undef, float {}, i32 0\n  {} = shufflevector <4 x float> {}, <4 x float> undef, <4 x i32> zeroinitializer\n  store <4 x float> {}, ptr {}, align 8\n",
                    t, raw, f, t, v0, f, vs, v0, vs, dp
                ));
                obj
            }
            "simd_f32x4_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let f = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <4 x float> {}, i32 {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    i32x, idx, f, v, i32x, b, f, z, b
                ));
                z
            }
            "simd_f32x4_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 16);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = fadd <4 x float> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = fsub <4 x float> {}, {}\n", res, va, vb)),
                    Some(2) => self.code.push_str(&format!("  {} = fmul <4 x float> {}, {}\n", res, va, vb)),
                    Some(3) => self.code.push_str(&format!("  {} = fdiv <4 x float> {}, {}\n", res, va, vb)),
                    Some(4) => self.code.push_str(&format!("  {} = call <4 x float> @llvm.minnum.v4f32(<4 x float> {}, <4 x float> {})\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = call <4 x float> @llvm.maxnum.v4f32(<4 x float> {}, <4 x float> {})\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let r3 = self.fresh_tmp();
                        let r4 = self.fresh_tmp();
                        let r5 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let c2 = self.fresh_tmp();
                        let c3 = self.fresh_tmp();
                        let c4 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        let s2 = self.fresh_tmp();
                        let s3 = self.fresh_tmp();
                        let s4 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = fadd <4 x float> {}, {}\n  {} = fsub <4 x float> {}, {}\n  {} = fmul <4 x float> {}, {}\n  {} = fdiv <4 x float> {}, {}\n  {} = call <4 x float> @llvm.minnum.v4f32(<4 x float> {}, <4 x float> {})\n  {} = call <4 x float> @llvm.maxnum.v4f32(<4 x float> {}, <4 x float> {})\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = icmp eq i64 {}, 2\n  {} = icmp eq i64 {}, 3\n  {} = icmp eq i64 {}, 4\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, r3, va, vb, r4, va, vb, r5, va, vb,
                            c0, opv, c1, opv, c2, opv, c3, opv, c4, opv,
                            s1, c4, r4, r5, s2, c3, r3, s1, s3, c2, r2, s2, s4, c1, r1, s3, res, c0, r0, s4
                        ));
                    }
                }
                self.code.push_str(&format!("  store <4 x float> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_f32x4_fma" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, &mut temps)?;
                let vc = self.lower_simd_vec_reg(&args[2].value, "<4 x float>", 16, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 16);
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call <4 x float> @llvm.fma.v4f32(<4 x float> {}, <4 x float> {}, <4 x float> {})\n  store <4 x float> {}, ptr {}, align 8\n",
                    res, va, vb, vc, res, dp
                ));
                obj
            }
            "simd_f32x4_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call float @llvm.vector.reduce.fadd.v4f32(float -0.0, <4 x float> {})\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    sum, v, b, sum, z, b
                ));
                z
            }
            "simd_f32x4_dot" if args.len() == 2 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, &mut temps)?;
                let prod = self.fresh_tmp();
                let lo = self.fresh_tmp();
                let hi = self.fresh_tmp();
                let p2 = self.fresh_tmp();
                let e0 = self.fresh_tmp();
                let e1 = self.fresh_tmp();
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fmul <4 x float> {}, {}\n  {} = shufflevector <4 x float> {}, <4 x float> poison, <2 x i32> <i32 0, i32 1>\n  {} = shufflevector <4 x float> {}, <4 x float> poison, <2 x i32> <i32 2, i32 3>\n  {} = fadd <2 x float> {}, {}\n  {} = extractelement <2 x float> {}, i32 0\n  {} = extractelement <2 x float> {}, i32 1\n  {} = fadd float {}, {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    prod, va, vb, lo, prod, hi, prod, p2, lo, hi, e0, p2, e1, p2, sum, e0, e1, b, sum, z, b
                ));
                z
            }
            "simd_f64x4_new" if args.len() == 4 => {
                let mut ds = Vec::new();
                for a in args {
                    let raw = self.lower_expr_borrowed(&a.value, &mut temps)?;
                    let d = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = bitcast i64 {} to double\n", d, raw));
                    ds.push(d);
                }
                let (obj, dp) = alloc_vec(self, 32);
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x double> undef, double {}, i32 0\n  {} = insertelement <4 x double> {}, double {}, i32 1\n  {} = insertelement <4 x double> {}, double {}, i32 2\n  {} = insertelement <4 x double> {}, double {}, i32 3\n  store <4 x double> {}, ptr {}, align 8\n",
                    v0, ds[0], v1, v0, ds[1], v2, v1, ds[2], v3, v2, ds[3], v3, dp
                ));
                obj
            }
            "simd_f64x4_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let d = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = insertelement <4 x double> undef, double {}, i32 0\n  {} = shufflevector <4 x double> {}, <4 x double> undef, <4 x i32> zeroinitializer\n  store <4 x double> {}, ptr {}, align 8\n",
                    d, raw, v0, d, vs, v0, vs, dp
                ));
                obj
            }
            "simd_f64x4_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <4 x double> {}, i32 {}\n  {} = bitcast double {} to i64\n",
                    i32x, idx, d, v, i32x, b, d
                ));
                b
            }
            "simd_f64x4_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 32);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = fadd <4 x double> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = fsub <4 x double> {}, {}\n", res, va, vb)),
                    Some(2) => self.code.push_str(&format!("  {} = fmul <4 x double> {}, {}\n", res, va, vb)),
                    Some(3) => self.code.push_str(&format!("  {} = fdiv <4 x double> {}, {}\n", res, va, vb)),
                    Some(4) => self.code.push_str(&format!("  {} = call <4 x double> @llvm.minnum.v4f64(<4 x double> {}, <4 x double> {})\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = call <4 x double> @llvm.maxnum.v4f64(<4 x double> {}, <4 x double> {})\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let r3 = self.fresh_tmp();
                        let r4 = self.fresh_tmp();
                        let r5 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let c2 = self.fresh_tmp();
                        let c3 = self.fresh_tmp();
                        let c4 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        let s2 = self.fresh_tmp();
                        let s3 = self.fresh_tmp();
                        let s4 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = fadd <4 x double> {}, {}\n  {} = fsub <4 x double> {}, {}\n  {} = fmul <4 x double> {}, {}\n  {} = fdiv <4 x double> {}, {}\n  {} = call <4 x double> @llvm.minnum.v4f64(<4 x double> {}, <4 x double> {})\n  {} = call <4 x double> @llvm.maxnum.v4f64(<4 x double> {}, <4 x double> {})\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = icmp eq i64 {}, 2\n  {} = icmp eq i64 {}, 3\n  {} = icmp eq i64 {}, 4\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, r3, va, vb, r4, va, vb, r5, va, vb,
                            c0, opv, c1, opv, c2, opv, c3, opv, c4, opv,
                            s1, c4, r4, r5, s2, c3, r3, s1, s3, c2, r2, s2, s4, c1, r1, s3, res, c0, r0, s4
                        ));
                    }
                }
                self.code.push_str(&format!("  store <4 x double> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_f64x4_fma" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, &mut temps)?;
                let vc = self.lower_simd_vec_reg(&args[2].value, "<4 x double>", 32, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 32);
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call <4 x double> @llvm.fma.v4f64(<4 x double> {}, <4 x double> {}, <4 x double> {})\n  store <4 x double> {}, ptr {}, align 8\n",
                    res, va, vb, vc, res, dp
                ));
                obj
            }
            "simd_f64x4_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call double @llvm.vector.reduce.fadd.v4f64(double -0.0, <4 x double> {})\n  {} = bitcast double {} to i64\n",
                    sum, v, b, sum
                ));
                b
            }
            "simd_f64x4_dot" if args.len() == 2 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, &mut temps)?;
                let a0 = self.fresh_tmp();
                let a1 = self.fresh_tmp();
                let b0 = self.fresh_tmp();
                let b1 = self.fresh_tmp();
                let p0 = self.fresh_tmp();
                let p2 = self.fresh_tmp();
                let e0 = self.fresh_tmp();
                let e1 = self.fresh_tmp();
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = shufflevector <4 x double> {}, <4 x double> poison, <2 x i32> <i32 0, i32 1>\n  {} = shufflevector <4 x double> {}, <4 x double> poison, <2 x i32> <i32 2, i32 3>\n  {} = shufflevector <4 x double> {}, <4 x double> poison, <2 x i32> <i32 0, i32 1>\n  {} = shufflevector <4 x double> {}, <4 x double> poison, <2 x i32> <i32 2, i32 3>\n  {} = fmul <2 x double> {}, {}\n  {} = call <2 x double> @llvm.fma.v2f64(<2 x double> {}, <2 x double> {}, <2 x double> {})\n  {} = extractelement <2 x double> {}, i32 0\n  {} = extractelement <2 x double> {}, i32 1\n  {} = fadd double {}, {}\n  {} = bitcast double {} to i64\n",
                    a0, va, a1, va, b0, vb, b1, vb, p0, a0, b0, p2, a1, b1, p0, e0, p2, e1, p2, sum, e0, e1, b, sum
                ));
                b
            }
            "simd_i32x4_new" if args.len() == 4 => {
                let mut vs = Vec::new();
                for a in args {
                    let raw = self.lower_expr_borrowed(&a.value, &mut temps)?;
                    let t = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = trunc i64 {} to i32\n", t, raw));
                    vs.push(t);
                }
                let (obj, dp) = alloc_vec(self, 16);
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x i32> undef, i32 {}, i32 0\n  {} = insertelement <4 x i32> {}, i32 {}, i32 1\n  {} = insertelement <4 x i32> {}, i32 {}, i32 2\n  {} = insertelement <4 x i32> {}, i32 {}, i32 3\n  store <4 x i32> {}, ptr {}, align 8\n",
                    v0, vs[0], v1, v0, vs[1], v2, v1, vs[2], v3, v2, vs[3], v3, dp
                ));
                obj
            }
            "simd_i32x4_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let t = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = insertelement <4 x i32> undef, i32 {}, i32 0\n  {} = shufflevector <4 x i32> {}, <4 x i32> undef, <4 x i32> zeroinitializer\n  store <4 x i32> {}, ptr {}, align 8\n",
                    t, raw, v0, t, vs, v0, vs, dp
                ));
                obj
            }
            "simd_i32x4_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x i32>", 16, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let el = self.fresh_tmp();
                let ex = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <4 x i32> {}, i32 {}\n  {} = sext i32 {} to i64\n",
                    i32x, idx, el, v, i32x, ex, el
                ));
                ex
            }
            "simd_i32x4_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x i32>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x i32>", 16, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 16);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = add <4 x i32> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = sub <4 x i32> {}, {}\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = mul <4 x i32> {}, {}\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = add <4 x i32> {}, {}\n  {} = sub <4 x i32> {}, {}\n  {} = mul <4 x i32> {}, {}\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = select i1 {}, <4 x i32> {}, <4 x i32> {}\n  {} = select i1 {}, <4 x i32> {}, <4 x i32> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, c0, opv, c1, opv, s1, c1, r1, r2, res, c0, r0, s1
                        ));
                    }
                }
                self.code.push_str(&format!("  store <4 x i32> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_i32x4_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x i32>", 16, &mut temps)?;
                let sum = self.fresh_tmp();
                let ex = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> {})\n  {} = sext i32 {} to i64\n",
                    sum, v, ex, sum
                ));
                ex
            }
            "simd_i64x4_new" if args.len() == 4 => {
                let mut vs = Vec::new();
                for a in args {
                    vs.push(self.lower_expr_borrowed(&a.value, &mut temps)?);
                }
                let (obj, dp) = alloc_vec(self, 32);
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x i64> undef, i64 {}, i32 0\n  {} = insertelement <4 x i64> {}, i64 {}, i32 1\n  {} = insertelement <4 x i64> {}, i64 {}, i32 2\n  {} = insertelement <4 x i64> {}, i64 {}, i32 3\n  store <4 x i64> {}, ptr {}, align 8\n",
                    v0, vs[0], v1, v0, vs[1], v2, v1, vs[2], v3, v2, vs[3], v3, dp
                ));
                obj
            }
            "simd_i64x4_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x i64> undef, i64 {}, i32 0\n  {} = shufflevector <4 x i64> {}, <4 x i64> undef, <4 x i32> zeroinitializer\n  store <4 x i64> {}, ptr {}, align 8\n",
                    v0, raw, vs, v0, vs, dp
                ));
                obj
            }
            "simd_i64x4_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x i64>", 32, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let el = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <4 x i64> {}, i32 {}\n",
                    i32x, idx, el, v, i32x
                ));
                el
            }
            "simd_i64x4_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x i64>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x i64>", 32, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 32);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = add <4 x i64> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = sub <4 x i64> {}, {}\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = mul <4 x i64> {}, {}\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = add <4 x i64> {}, {}\n  {} = sub <4 x i64> {}, {}\n  {} = mul <4 x i64> {}, {}\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = select i1 {}, <4 x i64> {}, <4 x i64> {}\n  {} = select i1 {}, <4 x i64> {}, <4 x i64> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, c0, opv, c1, opv, s1, c1, r1, r2, res, c0, r0, s1
                        ));
                    }
                }
                self.code.push_str(&format!("  store <4 x i64> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_i64x4_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x i64>", 32, &mut temps)?;
                let sum = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @llvm.vector.reduce.add.v4i64(<4 x i64> {})\n",
                    sum, v
                ));
                sum
            }
            "simd_u8x16_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let t = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i8\n  {} = insertelement <16 x i8> undef, i8 {}, i32 0\n  {} = shufflevector <16 x i8> {}, <16 x i8> undef, <16 x i32> zeroinitializer\n  store <16 x i8> {}, ptr {}, align 8\n",
                    t, raw, v0, t, vs, v0, vs, dp
                ));
                obj
            }
            "simd_u8x16_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<16 x i8>", 16, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let el = self.fresh_tmp();
                let ex = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <16 x i8> {}, i32 {}\n  {} = zext i8 {} to i64\n",
                    i32x, idx, el, v, i32x, ex, el
                ));
                ex
            }
            "simd_u8x16_set_lane" if args.len() == 3 => {
                let vh = self.lower_expr_owned(&args[0].value, expected_ty)?;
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
                uniq
            }
            "simd_u8x16_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<16 x i8>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<16 x i8>", 16, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 16);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = add <16 x i8> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = sub <16 x i8> {}, {}\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = xor <16 x i8> {}, {}\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = add <16 x i8> {}, {}\n  {} = sub <16 x i8> {}, {}\n  {} = xor <16 x i8> {}, {}\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = select i1 {}, <16 x i8> {}, <16 x i8> {}\n  {} = select i1 {}, <16 x i8> {}, <16 x i8> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, c0, opv, c1, opv, s1, c1, r1, r2, res, c0, r0, s1
                        ));
                    }
                }
                self.code.push_str(&format!("  store <16 x i8> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_u8x16_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<16 x i8>", 16, &mut temps)?;
                let ext = self.fresh_tmp();
                // Zero-extend <16 x i8> -> <16 x i32> so sum doesn't wrap at 255!
                let sum32 = self.fresh_tmp();
                let sum64 = self.fresh_tmp();
                let mut acc = "0".to_string();
                self.code.push_str(&format!("  {} = zext <16 x i8> {} to <16 x i32>\n", ext, v));
                for lane in 0..16 {
                    let el = self.fresh_tmp();
                    let nxt = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = extractelement <16 x i32> {}, i32 {}\n  {} = add i32 {}, {}\n",
                        el, ext, lane, nxt, acc, el
                    ));
                    acc = nxt;
                }
                self.code.push_str(&format!(
                    "  {} = add i32 {}, 0\n  {} = zext i32 {} to i64\n",
                    sum32, acc, sum64, sum32
                ));
                sum64
            }
            "simd_bytes_cmpeq_mask16" if args.len() == 3 => {
                let buf = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let off = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let tgt = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                self.emit_simd_bytes_cmp_mask16(&buf, &off, &tgt, "eq")
            }
            "simd_bytes_cmplt_mask16" if args.len() == 3 => {
                let buf = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let off = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let bnd = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                self.emit_simd_bytes_cmp_mask16(&buf, &off, &bnd, "ult")
            }
            "simd_bytes_cmpgt_mask16" if args.len() == 3 => {
                let buf = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let off = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let bnd = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                self.emit_simd_bytes_cmp_mask16(&buf, &off, &bnd, "ugt")
            }
            "simd_u8x16_load_bytes" if args.len() == 2 => {
                let buf = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let off = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let vec = self.emit_simd_mem_load_reg(&buf, &off, "<16 x i8>", 16, 1, 1);
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!("  store <16 x i8> {}, ptr {}, align 8\n", vec, dp));
                obj
            }
            "simd_u8x16_cmpeq_mask" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<16 x i8>", 16, &mut temps)?;
                let tgt = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let t8 = self.fresh_tmp();
                let s0 = self.fresh_tmp();
                let splat = self.fresh_tmp();
                let cmp = self.fresh_tmp();
                let m16 = self.fresh_tmp();
                let m64 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i8\n  {} = insertelement <16 x i8> undef, i8 {}, i32 0\n  {} = shufflevector <16 x i8> {}, <16 x i8> undef, <16 x i32> zeroinitializer\n  {} = icmp eq <16 x i8> {}, {}\n  {} = bitcast <16 x i1> {} to i16\n  {} = zext i16 {} to i64\n",
                    t8, tgt, s0, t8, splat, s0, cmp, v, splat, m16, cmp, m64, m16
                ));
                m64
            }
            "simd_u8x16_cmpeq_vec_mask" if args.len() == 2 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<16 x i8>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<16 x i8>", 16, &mut temps)?;
                let cmp = self.fresh_tmp();
                let m16 = self.fresh_tmp();
                let m64 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = icmp eq <16 x i8> {}, {}\n  {} = bitcast <16 x i1> {} to i16\n  {} = zext i16 {} to i64\n",
                    cmp, va, vb, m16, cmp, m64, m16
                ));
                m64
            }
            "simd_u8x16_cmplt_mask" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<16 x i8>", 16, &mut temps)?;
                let bnd = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let t8 = self.fresh_tmp();
                let s0 = self.fresh_tmp();
                let splat = self.fresh_tmp();
                let cmp = self.fresh_tmp();
                let m16 = self.fresh_tmp();
                let m64 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i8\n  {} = insertelement <16 x i8> undef, i8 {}, i32 0\n  {} = shufflevector <16 x i8> {}, <16 x i8> undef, <16 x i32> zeroinitializer\n  {} = icmp ult <16 x i8> {}, {}\n  {} = bitcast <16 x i1> {} to i16\n  {} = zext i16 {} to i64\n",
                    t8, bnd, s0, t8, splat, s0, cmp, v, splat, m16, cmp, m64, m16
                ));
                m64
            }
            "simd_u8x16_shuffle" if args.len() == 2 => {
                let vt = self.lower_simd_vec_reg(&args[0].value, "<16 x i8>", 16, &mut temps)?;
                let vi = self.lower_simd_vec_reg(&args[1].value, "<16 x i8>", 16, &mut temps)?;
                self.slot_id += 1;
                let tslot = format!("%stbl_{}", self.slot_id);
                self.entry_allocas
                    .push_str(&format!("  {} = alloca <16 x i8>, align 16\n", tslot));
                self.code.push_str(&format!("  store <16 x i8> {}, ptr {}, align 16\n", vt, tslot));
                let mut acc = "zeroinitializer".to_string();
                for lane in 0..16 {
                    let idx8 = self.fresh_tmp();
                    let inb = self.fresh_tmp();
                    let safe_idx = self.fresh_tmp();
                    let idx64 = self.fresh_tmp();
                    let ep = self.fresh_tmp();
                    let val = self.fresh_tmp();
                    let sel = self.fresh_tmp();
                    let nxt = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = extractelement <16 x i8> {}, i32 {}\n  {} = icmp ult i8 {}, 16\n  {} = select i1 {}, i8 {}, i8 0\n  {} = zext i8 {} to i64\n  {} = getelementptr inbounds i8, ptr {}, i64 {}\n  {} = load i8, ptr {}, align 1\n  {} = select i1 {}, i8 {}, i8 0\n  {} = insertelement <16 x i8> {}, i8 {}, i32 {}\n",
                        idx8, vi, lane, inb, idx8, safe_idx, inb, idx8, idx64, safe_idx, ep, tslot, idx64, val, ep, sel, inb, val, nxt, acc, sel, lane
                    ));
                    acc = nxt;
                }
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!("  store <16 x i8> {}, ptr {}, align 8\n", acc, dp));
                obj
            }
            "simd_f32x4_load" if args.len() == 2 => {
                let xs = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let off = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let vec = self.emit_simd_mem_load_reg(&xs, &off, "<4 x float>", 4, 4, 4);
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!("  store <4 x float> {}, ptr {}, align 8\n", vec, dp));
                obj
            }
            "simd_f64x4_load" if args.len() == 2 => {
                let xs = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let off = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let vec = self.emit_simd_mem_load_reg(&xs, &off, "<4 x double>", 4, 8, 8);
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!("  store <4 x double> {}, ptr {}, align 8\n", vec, dp));
                obj
            }
            "simd_f32x4_select" if args.len() == 3 => {
                let m = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let va = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[2].value, "<4 x float>", 16, &mut temps)?;
                let res = self.emit_simd_select_reg(&m, &va, &vb, "<4 x float>", 4);
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!("  store <4 x float> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_f64x4_select" if args.len() == 3 => {
                let m = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let va = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[2].value, "<4 x double>", 32, &mut temps)?;
                let res = self.emit_simd_select_reg(&m, &va, &vb, "<4 x double>", 4);
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!("  store <4 x double> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_f32x8_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = insertelement <8 x float> undef, float {}, i32 0\n  {} = shufflevector <8 x float> {}, <8 x float> undef, <8 x i32> zeroinitializer\n  store <8 x float> {}, ptr {}, align 8\n",
                    t, raw, f, t, v0, f, vs, v0, vs, dp
                ));
                obj
            }
            "simd_f32x8_from_halves" if args.len() == 2 => {
                let vlo = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let vhi = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, &mut temps)?;
                let v8 = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!(
                    "  {} = shufflevector <4 x float> {}, <4 x float> {}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n  store <8 x float> {}, ptr {}, align 8\n",
                    v8, vlo, vhi, v8, dp
                ));
                obj
            }
            "simd_f32x8_load" if args.len() == 2 => {
                let xs = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let off = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let vec = self.emit_simd_mem_load_reg(&xs, &off, "<8 x float>", 8, 4, 4);
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!("  store <8 x float> {}, ptr {}, align 8\n", vec, dp));
                obj
            }
            "simd_f32x8_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<8 x float>", 32, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let f = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <8 x float> {}, i32 {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    i32x, idx, f, v, i32x, b, f, z, b
                ));
                z
            }
            "simd_f32x8_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<8 x float>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<8 x float>", 32, &mut temps)?;
                let res = self.emit_simd_float_binop_reg(&va, &vb, &args[2].value, "<8 x float>", "v8f32", &mut temps)?;
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!("  store <8 x float> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_f32x8_fma" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<8 x float>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<8 x float>", 32, &mut temps)?;
                let vc = self.lower_simd_vec_reg(&args[2].value, "<8 x float>", 32, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 32);
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call <8 x float> @llvm.fma.v8f32(<8 x float> {}, <8 x float> {}, <8 x float> {})\n  store <8 x float> {}, ptr {}, align 8\n",
                    res, va, vb, vc, res, dp
                ));
                obj
            }
            "simd_f32x8_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<8 x float>", 32, &mut temps)?;
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> {})\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    sum, v, b, sum, z, b
                ));
                z
            }
            "simd_f32x8_dot" if args.len() == 2 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<8 x float>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<8 x float>", 32, &mut temps)?;
                let prod = self.fresh_tmp();
                let lo4 = self.fresh_tmp();
                let hi4 = self.fresh_tmp();
                let p4 = self.fresh_tmp();
                let lo2 = self.fresh_tmp();
                let hi2 = self.fresh_tmp();
                let p2 = self.fresh_tmp();
                let e0 = self.fresh_tmp();
                let e1 = self.fresh_tmp();
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fmul <8 x float> {}, {}\n  {} = shufflevector <8 x float> {}, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  {} = shufflevector <8 x float> {}, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n  {} = fadd <4 x float> {}, {}\n  {} = shufflevector <4 x float> {}, <4 x float> poison, <2 x i32> <i32 0, i32 1>\n  {} = shufflevector <4 x float> {}, <4 x float> poison, <2 x i32> <i32 2, i32 3>\n  {} = fadd <2 x float> {}, {}\n  {} = extractelement <2 x float> {}, i32 0\n  {} = extractelement <2 x float> {}, i32 1\n  {} = fadd float {}, {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    prod, va, vb, lo4, prod, hi4, prod, p4, lo4, hi4, lo2, p4, hi2, p4, p2, lo2, hi2, e0, p2, e1, p2, sum, e0, e1, b, sum, z, b
                ));
                z
            }
            "simd_f32x8_select" if args.len() == 3 => {
                let m = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let va = self.lower_simd_vec_reg(&args[1].value, "<8 x float>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[2].value, "<8 x float>", 32, &mut temps)?;
                let res = self.emit_simd_select_reg(&m, &va, &vb, "<8 x float>", 8);
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!("  store <8 x float> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            _ => return Ok(None),
        };
        self.flush_temps(&temps);
        Ok(Some(out))
    }

    pub(super) fn infer_expr_type(&self, expr: &Expr) -> TypeExpr {
        self.infer_expr_type_with(expr, &BTreeMap::new())
    }

    pub(super) fn infer_expr_type_with(&self, expr: &Expr, extra_vars: &BTreeMap<String, TypeExpr>) -> TypeExpr {
        match &expr.kind {
            ExprKind::Int(_) => named_ty("Int"),
            ExprKind::Float(_) => named_ty("Float"),
            ExprKind::Bool(_) => named_ty("Bool"),
            ExprKind::Str(_) => named_ty("Text"),
            ExprKind::Ident(s) => {
                if s == "None" {
                    return generic_ty("Option", vec![named_ty("Any")]);
                }
                if let Some(ty) = extra_vars.get(s) {
                    return ty.clone();
                }
                if let Some(ty) = self.var_types.get(s) {
                    return ty.clone();
                }
                if let Some(vl) = self.enum_variants.get(s) {
                    return named_ty(&vl.enum_name);
                }
                named_ty("Any")
            }
            ExprKind::RecordLit { name, .. } => named_ty(name),
            ExprKind::List(elems) => {
                if let Some(first) = elems.first() {
                    generic_ty("List", vec![self.infer_expr_type_with(first, extra_vars)])
                } else {
                    generic_ty("List", vec![named_ty("Any")])
                }
            }
            ExprKind::Tuple(elems) => TypeExpr::Tuple(
                elems.iter().map(|e| self.infer_expr_type_with(e, extra_vars)).collect(),
                expr.span,
            ),
            ExprKind::TupleIndex { target, index } => {
                let tt = resolve_alias_ty(&self.infer_expr_type_with(target, extra_vars), self.alias_bases);
                if let TypeExpr::Tuple(es, _) = tt {
                    if let Some(et) = es.get(*index) {
                        return et.clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Cast { ty, .. } => ty.clone(),
            ExprKind::TryCast { ty, .. } => generic_ty("Result", vec![ty.clone(), named_ty("Text")]),
            ExprKind::ArrayRepeat { value, len } => TypeExpr::Array {
                elem: Box::new(self.infer_expr_type_with(value, extra_vars)),
                len: *len,
                span: expr.span,
            },
            ExprKind::Unsafe(b) => self.infer_block_type_with(b, extra_vars),
            ExprKind::Binary { op: BinOp::Concat, .. } => named_ty("Text"),
            ExprKind::Binary {
                op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or,
                ..
            } => named_ty("Bool"),
            ExprKind::Binary { op, left, right } => {
                let lt = self.infer_expr_type_with(left, extra_vars);
                let rt = self.infer_expr_type_with(right, extra_vars);
                if matches!(left.kind, ExprKind::Int(_) | ExprKind::Float(_))
                    && scalar_kind_of_ty(&rt, self.alias_bases).is_some()
                {
                    rt
                } else if scalar_kind_of_ty(&lt, self.alias_bases).is_some() {
                    lt
                } else if scalar_kind_of_ty(&rt, self.alias_bases).is_some() {
                    rt
                } else if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod)
                    && (is_float_type_expr(&lt, self.alias_bases)
                        || is_float_type_expr(&rt, self.alias_bases))
                {
                    named_ty("Float")
                } else {
                    named_ty("Int")
                }
            }
            ExprKind::Unary { op: UnOp::Not, .. } => named_ty("Bool"),
            ExprKind::Unary { op: op @ (UnOp::Neg | UnOp::BitNot), expr: inner } => {
                let it = self.infer_expr_type_with(inner, extra_vars);
                if scalar_kind_of_ty(&it, self.alias_bases).is_some() {
                    it
                } else if matches!(op, UnOp::Neg) && is_float_type_expr(&it, self.alias_bases) {
                    named_ty("Float")
                } else {
                    named_ty("Int")
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if let Some(vl) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                        return named_ty(&vl.enum_name);
                    }
                }
                let obj_ty = resolve_alias_ty(&self.infer_expr_type_with(target, extra_vars), self.alias_bases);
                if let TypeExpr::Named { name: rname, .. } = obj_ty {
                    if let Some(layout) = self.records.get(&rname) {
                        if let Some(fl) = layout.fields.iter().find(|f| f.name == *field) {
                            return fl.ty.clone();
                        }
                    }
                }
                named_ty("Any")
            }
            ExprKind::Index { target, .. } => {
                let tt = self.infer_expr_type_with(target, extra_vars);
                self.list_elem_ty(&tt).unwrap_or_else(|| named_ty("Any"))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Field { target, field } if field == "parse" => {
                    if let ExprKind::Ident(rname) = &target.kind {
                        return generic_ty("Result", vec![named_ty(rname), named_ty("Int")]);
                    }
                    named_ty("Any")
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::Ident(ename) = &target.kind {
                        if let Some(vl) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                            return named_ty(&vl.enum_name);
                        }
                    }
                    let recv_ty = resolve_alias_ty(
                        &self.infer_expr_type_with(target, extra_vars),
                        self.alias_bases,
                    );
                    if let TypeExpr::Dyn { interface, .. } = recv_ty {
                        if let Some(layout) = self.dyn_interfaces.get(&interface) {
                            if let Some(dm) = layout.methods.iter().find(|m| m.name == *field) {
                                return dm.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    named_ty("Any")
                }
                ExprKind::Ident(f) => {
                    if f == "__make_closure" {
                        if let Some(a0) = args.first() {
                            if let ExprKind::Str(csym) = &a0.value.kind {
                                if let Some(meta) = self.fn_metas.get(csym) {
                                    return TypeExpr::Fn {
                                        params: meta.param_tys.iter().skip(1).cloned().collect(),
                                        ret: meta.ret_ty.clone().map(Box::new),
                                        span: expr.span,
                                    };
                                }
                            }
                        }
                    }
                    if f == "__call_closure" {
                        if let Some(a0) = args.first() {
                            let cty = resolve_alias_ty(
                                &self.infer_expr_type_with(&a0.value, extra_vars),
                                self.alias_bases,
                            );
                            if let TypeExpr::Fn { ret, .. } = cty {
                                return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    if f == "__box_dyn" {
                        if let Some(a1) = args.get(1) {
                            if let ExprKind::Str(vsym) = &a1.value.kind {
                                if let Some(iface) = self.vtable_ifaces.get(vsym) {
                                    return TypeExpr::Dyn {
                                        interface: iface.clone(),
                                        args: vec![],
                                        span: expr.span,
                                    };
                                }
                            }
                        }
                    }
                    if f == "Ok" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Result", vec![self.infer_expr_type_with(&args[0].value, extra_vars), named_ty("Any")]);
                    }
                    if f == "Err" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Result", vec![named_ty("Any"), self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "Some" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Option", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "push" && args.len() == 2 {
                        let lt = self.infer_expr_type_with(&args[0].value, extra_vars);
                        if self.list_elem_ty(&lt).is_some_and(|e| e.display_name() != "Any") {
                            return lt;
                        }
                        return generic_ty("List", vec![self.infer_expr_type_with(&args[1].value, extra_vars)]);
                    }
                    if f == "list_filled" && args.len() == 2 {
                        return generic_ty("List", vec![self.infer_expr_type_with(&args[1].value, extra_vars)]);
                    }
                    if f == "list_pop_shrink" && args.len() == 1 {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if f == "block_on" && args.len() == 1 {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if f == "async_task" && args.len() == 1 {
                        return generic_ty("Future", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "future_poll" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if f == "future_wait_hint" && args.len() == 1 {
                        return named_ty("Int");
                    }
                    if f == "future_result" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: fa, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Future" && !fa.is_empty() {
                                return fa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if (f == "mutex_get" || f == "__cell_get") && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ma, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if (name == "Mutex" || name == "Cell") && !ma.is_empty() {
                                return ma[0].clone();
                            }
                        }
                    }
                    if (f == "chan_recv" || f == "chan_try_recv") && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ca, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Channel" && !ca.is_empty() {
                                return generic_ty("Option", vec![ca[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if f == "weak_new" && args.len() == 1 {
                        return generic_ty("Weak", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "weak_upgrade" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: wa, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Weak" && !wa.is_empty() {
                                return generic_ty("Option", vec![wa[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if f == "weak_is_alive" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if f == "c_fn_ptr" && args.len() == 1 {
                        return generic_ty("Ptr", vec![named_ty("CVoid")]);
                    }
                    if (f == "ptr_read" || f == "volatile_read") && args.len() == 1 {
                        let pty = self.infer_expr_type_with(&args[0].value, extra_vars);
                        if let Some(elem) = self.ptr_pointee_ty(&pty) {
                            return elem;
                        }
                    }
                    if (f == "__ptr_add" || f == "ptr_add") && !args.is_empty() {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if (f == "ptr_of" || f == "mut_ptr_of") && args.len() == 1 {
                        let raw_inner = self.infer_expr_type_with(&args[0].value, extra_vars);
                        let inner = match resolve_alias_ty(&raw_inner, self.alias_bases) {
                            TypeExpr::Array { elem, .. } => *elem,
                            _ => raw_inner,
                        };
                        let pname = if f == "mut_ptr_of" { "MutPtr" } else { "Ptr" };
                        return generic_ty(pname, vec![inner]);
                    }
                    if matches!(
                        f.as_str(),
                        "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub"
                    ) && !args.is_empty()
                    {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if let Some(meta) = self.fn_metas.get(f) {
                        if let Some(rt) = &meta.ret_ty {
                            return rt.clone();
                        }
                    }
                    if let Some(vl) = self.enum_variants.get(f) {
                        return named_ty(&vl.enum_name);
                    }
                    named_ty("Any")
                }
                _ => named_ty("Any"),
            },
            ExprKind::If { then_block, else_branch, .. } => {
                let then_ty = self.infer_block_type_with(then_block, extra_vars);
                if then_ty.display_name() != "Any" {
                    return then_ty;
                }
                if let Some(eb) = else_branch {
                    return self.infer_expr_type_with(eb, extra_vars);
                }
                named_ty("Any")
            }
            ExprKind::Match { scrutinee, arms } => {
                let st = self.infer_expr_type_with(scrutinee, extra_vars);
                for arm in arms {
                    let mut arm_vars = extra_vars.clone();
                    for p in &arm.patterns {
                        self.bind_pattern_types_for_infer(&st, p, &mut arm_vars);
                    }
                    let t = self.infer_expr_type_with(&arm.body, &arm_vars);
                    if t.display_name() != "Any" {
                        return t;
                    }
                }
                named_ty("Any")
            }
            ExprKind::Block(blk) => self.infer_block_type_with(blk, extra_vars),
            _ => named_ty("Any"),
        }
    }

    pub(super) fn bind_pattern_types_for_infer(&self, sty: &TypeExpr, pat: &Pattern, out: &mut BTreeMap<String, TypeExpr>) {
        let base = resolve_alias_ty(sty, self.alias_bases);
        match pat {
            Pattern::Ident(s, _) if s != "_" => {
                out.insert(s.clone(), sty.clone());
            }
            Pattern::Tuple(ps, _) => {
                let elems = match &base {
                    TypeExpr::Tuple(es, _) => es.clone(),
                    _ => Vec::new(),
                };
                for (i, sp) in ps.iter().enumerate() {
                    let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_types_for_infer(&ety, sp, out);
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if b != "_" => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                out.insert(b.clone(), ptys.into_iter().next().unwrap_or_else(|| named_ty("Any")));
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                for (i, sp) in patterns.iter().enumerate() {
                    let pty = ptys.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_types_for_infer(&pty, sp, out);
                }
            }
            _ => {}
        }
    }

    pub(super) fn infer_block_type_with(&self, blk: &Block, extra_vars: &BTreeMap<String, TypeExpr>) -> TypeExpr {
        let mut local = extra_vars.clone();
        for s in &blk.stmts {
            if let Stmt::Let { name, ty, value, .. } = s {
                let lt = ty.clone().unwrap_or_else(|| self.infer_expr_type_with(value, &local));
                local.insert(name.clone(), lt);
            }
        }
        blk.tail
            .as_deref()
            .map(|t| self.infer_expr_type_with(t, &local))
            .unwrap_or_else(|| named_ty("Any"))
    }

    pub(super) fn resolve_field_layout(
        &self,
        obj_expr: &Expr,
        field: &str,
    ) -> Result<(usize, Option<LlvmFieldLayout>), String> {
        let obj_ty = resolve_alias_ty(&self.infer_expr_type(obj_expr), self.alias_bases);
        if let TypeExpr::Named { name: rname, .. } = obj_ty {
            if let Some(layout) = self.records.get(&rname) {
                if let Some((pos, fl)) = layout
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, f)| f.name == field)
                {
                    return Ok((pos, Some(fl.clone())));
                }
            }
        }
        let idx = self
            .field_to_idx
            .get(field)
            .copied()
            .ok_or_else(|| format!("unknown field `{}` in LLVM codegen", field))?;
        Ok((idx, None))
    }

    pub(super) fn is_rc_ident(&self, s: &str) -> bool {
        self.owned_rc_vars.contains(s)
            || self.borrowed_rc_vars.contains(s)
            || self.var_types.get(s).is_some_and(|t| self.type_is_rc(t))
    }

    pub(super) fn expr_produces_rc(&self, expr: &Expr) -> bool {
        if self.type_is_rc(&self.infer_expr_type(expr)) {
            return true;
        }
        match &expr.kind {
            ExprKind::RecordLit { .. }
            | ExprKind::List(_)
            | ExprKind::ArrayRepeat { .. }
            | ExprKind::Tuple(_)
            | ExprKind::Str(_) => true,
            ExprKind::Binary { op: BinOp::Concat, .. } => true,
            ExprKind::Ident(s) => {
                s == "None"
                    || self.is_rc_ident(s)
                    || (self.enum_tags.contains_key(s) && !self.var_ptrs.contains_key(s))
            }
            ExprKind::TupleIndex { target, index } => {
                let tt = resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases);
                if let TypeExpr::Tuple(es, _) = tt {
                    es.get(*index).is_some_and(|et| self.type_is_rc(et))
                } else {
                    false
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if self.enum_tags.contains_key(&format!("{}.{}", ename, field)) {
                        return true;
                    }
                }
                if let TypeExpr::Named { name: rname, .. } =
                    resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases)
                {
                    if let Some(cfl) = self
                        .records
                        .get(&rname)
                        .and_then(|rl| rl.c_layout.as_ref())
                        .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                    {
                        return self.is_c_value_type(&cfl.ty);
                    }
                }
                if let Ok((_, Some(fl))) = self.resolve_field_layout(target, field) {
                    return fl.is_rc;
                }
                false
            }
            ExprKind::Index { target, .. } => {
                let tt = self.infer_expr_type(target);
                self.list_elem_ty(&tt).is_some_and(|et| self.type_is_rc(&et))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Ident(f) => {
                    if f == "block_on" {
                        return args
                            .first()
                            .is_some_and(|a| self.type_is_rc(&self.infer_expr_type(&a.value)));
                    }
                    if f == "future_result" {
                        if let Some(a0) = args.first() {
                            if let TypeExpr::Named { name, args: fa, .. } =
                                resolve_alias_ty(&self.infer_expr_type(&a0.value), self.alias_bases)
                            {
                                if name == "Future" && !fa.is_empty() {
                                    return self.type_is_rc(&fa[0]);
                                }
                            }
                        }
                        return false;
                    }
                    if f == "mutex_get" || f == "__cell_get" {
                        if let Some(a0) = args.first() {
                            if let TypeExpr::Named { name, args: ma, .. } =
                                resolve_alias_ty(&self.infer_expr_type(&a0.value), self.alias_bases)
                            {
                                if (name == "Mutex" || name == "Cell") && !ma.is_empty() {
                                    return self.type_is_rc(&ma[0]);
                                }
                            }
                        }
                        return false;
                    }
                    if f == "ptr_read" || f == "volatile_read" {
                        if let Some(a0) = args.first() {
                            let pty = self.infer_expr_type(&a0.value);
                            if let Some(pt) = self.ptr_pointee_ty(&pty) {
                                return self.is_c_value_type(&pt);
                            }
                        }
                        return false;
                    }
                    matches!(
                        f.as_str(),
                        "Ok" | "Err" | "Some" | "push" | "list_filled" | "list_pop_shrink" | "yield_val" | "async_task" | "__box_dyn" | "__make_closure"
                    )
                        || (self.enum_tags.contains_key(f) && !self.fn_metas.contains_key(f))
                        || self.fn_metas.get(f).is_some_and(|m| m.returns_rc)
                }
                ExprKind::Field { target, field } => {
                    if field == "parse"
                        || matches!(&target.kind, ExprKind::Ident(e) if self.enum_tags.contains_key(&format!("{}.{}", e, field)))
                    {
                        return true;
                    }
                    let recv_ty = resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases);
                    if let TypeExpr::Dyn { interface, .. } = recv_ty {
                        if let Some(layout) = self.dyn_interfaces.get(&interface) {
                            if let Some(dm) = layout.methods.iter().find(|m| m.name == *field) {
                                return dm.returns_rc;
                            }
                        }
                    }
                    false
                }
                _ => false,
            },
            ExprKind::If { then_block, else_branch, .. } => {
                else_branch.is_some()
                    && (then_block.tail.as_deref().is_some_and(|t| self.expr_produces_rc(t))
                        || else_branch.as_deref().is_some_and(|e| self.expr_produces_rc(e)))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.expr_produces_rc(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.expr_produces_rc(t)),
            _ => false,
        }
    }

    pub(super) fn is_text_expr(&self, expr: &Expr) -> bool {
        let ty = self.infer_expr_type(expr);
        if is_text_type_expr(&ty, self.alias_bases) {
            return true;
        }
        match &expr.kind {
            ExprKind::Str(_) | ExprKind::Binary { op: BinOp::Concat, .. } => true,
            ExprKind::If { then_block, else_branch, .. } => {
                then_block.tail.as_deref().is_some_and(|t| self.is_text_expr(t))
                    || else_branch.as_deref().is_some_and(|e| self.is_text_expr(e))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.is_text_expr(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.is_text_expr(t)),
            _ => false,
        }
    }

    pub(super) fn is_float_expr(&self, expr: &Expr) -> bool {
        let ty = self.infer_expr_type(expr);
        if is_float_type_expr(&ty, self.alias_bases) {
            return true;
        }
        match &expr.kind {
            ExprKind::Float(_) => true,
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => self.is_float_expr(inner),
            ExprKind::Binary { op, left, right }
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod) =>
            {
                self.is_float_expr(left) || self.is_float_expr(right)
            }
            ExprKind::If { then_block, else_branch, .. } => {
                then_block.tail.as_deref().is_some_and(|t| self.is_float_expr(t))
                    || else_branch.as_deref().is_some_and(|e| self.is_float_expr(e))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.is_float_expr(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.is_float_expr(t)),
            _ => false,
        }
    }

    pub(super) fn resolve_variant_payload_tys(&self, scrutinee_base: &TypeExpr, variant_name: &str) -> Vec<TypeExpr> {
        if variant_name == "Some" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Option" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if variant_name == "Ok" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Result" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if variant_name == "Err" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Result" && args.len() >= 2 {
                    return vec![args[1].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if let Some(vl) = self.enum_variants.get(variant_name) {
            return vl.payload_tys.clone();
        }
        Vec::new()
    }

    pub(super) fn emit_compound_op(
        &mut self,
        cur: &str,
        rhs: &str,
        op: AssignOp,
        is_float: bool,
        sk: Option<ScalarKind>,
    ) -> String {
        self.emit_compound_op_nsw(cur, rhs, op, is_float, sk, false)
    }

    pub(super) fn emit_compound_op_nsw(
        &mut self,
        cur: &str,
        rhs: &str,
        op: AssignOp,
        is_float: bool,
        sk: Option<ScalarKind>,
        nsw: bool,
    ) -> String {
        if matches!(sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
            let fop = match op {
                AssignOp::AddSet => "fadd",
                AssignOp::SubSet => "fsub",
                AssignOp::MulSet => "fmul",
                AssignOp::DivSet => "fdiv",
                _ => return rhs.to_string(),
            };
            let is_f16 = sk == Some(ScalarKind::F16);
            let cf = if is_f16 { self.emit_f16_to_float(cur) } else { self.emit_bf16_to_float(cur) };
            let rf = if is_f16 { self.emit_f16_to_float(rhs) } else { self.emit_bf16_to_float(rhs) };
            let fres = self.fresh_tmp();
            self.code.push_str(&format!("  {} = {} float {}, {}\n", fres, fop, cf, rf));
            return if is_f16 { self.emit_float_to_f16(&fres) } else { self.emit_float_to_bf16(&fres) };
        }
        if sk == Some(ScalarKind::F32) {
            let fop = match op {
                AssignOp::AddSet => "fadd",
                AssignOp::SubSet => "fsub",
                AssignOp::MulSet => "fmul",
                AssignOp::DivSet => "fdiv",
                _ => return rhs.to_string(),
            };
            let c32 = self.fresh_tmp();
            let r32 = self.fresh_tmp();
            let cf = self.fresh_tmp();
            let rf = self.fresh_tmp();
            let fres = self.fresh_tmp();
            let b32 = self.fresh_tmp();
            let res = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = trunc i64 {} to i32\n  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = bitcast i32 {} to float\n  {} = {} float {}, {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                c32, cur, r32, rhs, cf, c32, rf, r32, fres, fop, cf, rf, b32, fres, res, b32
            ));
            return res;
        }
        if is_float {
            let cf = self.fresh_tmp();
            let rf = self.fresh_tmp();
            let fop = match op {
                AssignOp::AddSet => "fadd",
                AssignOp::SubSet => "fsub",
                AssignOp::MulSet => "fmul",
                AssignOp::DivSet => "fdiv",
                _ => return rhs.to_string(),
            };
            let fres = self.fresh_tmp();
            let res = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = bitcast i64 {} to double\n  {} = bitcast i64 {} to double\n  {} = {} double {}, {}\n  {} = bitcast double {} to i64\n",
                cf, cur, rf, rhs, fres, fop, cf, rf, res, fres
            ));
            return res;
        }
        let is_unsigned = sk.is_some_and(|k| k.is_unsigned());
        let is_signed_narrow = matches!(sk, Some(ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32));
        let use_nsw = nsw && matches!(sk, None | Some(ScalarKind::I64));
        let iop = match op {
            AssignOp::Set => return rhs.to_string(),
            AssignOp::AddSet => if use_nsw { "add nsw" } else { "add" },
            AssignOp::SubSet => if use_nsw { "sub nsw" } else { "sub" },
            AssignOp::MulSet => if use_nsw { "mul nsw" } else { "mul" },
            AssignOp::DivSet => if is_unsigned { "udiv" } else { "sdiv" },
            AssignOp::BitAndSet => "and",
            AssignOp::BitOrSet => "or",
            AssignOp::BitXorSet => "xor",
            AssignOp::ShlSet => "shl",
            AssignOp::ShrSet => if is_signed_narrow { "ashr" } else { "lshr" },
        };
        let res = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = {} i64 {}, {}\n", res, iop, cur, rhs));
        if let Some(k) = sk {
            self.normalize_scalar(&res, k)
        } else {
            res
        }
    }

    pub(super) fn infer_match_binding_type(&self, scrutinee_ty: &TypeExpr, variant_name: &str) -> TypeExpr {
        let base = resolve_alias_ty(scrutinee_ty, self.alias_bases);
        if variant_name == "Some" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Option" && !args.is_empty() {
                    return args[0].clone();
                }
            }
        }
        if variant_name == "Ok" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Result" && !args.is_empty() {
                    return args[0].clone();
                }
            }
        }
        if variant_name == "Err" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Result" && args.len() >= 2 {
                    return args[1].clone();
                }
            }
        }
        if let Some(vl) = self.enum_variants.get(variant_name) {
            if let Some(pty) = vl.payload_tys.first() {
                return pty.clone();
            }
        }
        named_ty("Any")
    }

    pub(super) fn emit_sync_fn(&mut self, f: &FnDecl, export_external: bool) -> Result<String, String> {
        let mut param_list = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            let pname = format!("%arg_{}", i);
            param_list.push(format!("i64 {}", pname));
            let slot = self.fresh_var_slot(&p.name);
            self.code
                .push_str(&format!("  store i64 {}, ptr {}\n", pname, slot));
            self.var_types.insert(p.name.clone(), p.ty.clone());
            if self.type_is_rc(&p.ty) {
                self.borrowed_rc_vars.insert(p.name.clone());
            }
            if p.is_inout {
                self.inout_vars.insert(p.name.clone());
            }
        }

        self.fn_returns_rc = self.fn_metas.get(&f.name).is_some_and(|m| m.returns_rc);
        self.fn_ret_ty = f.ret_ty.clone();
        let (uniq_vars, uniq_fields) = collect_always_unique_locals_interproc(
            &f.body,
            self.interproc_uniqueness,
            self.records,
        );
        self.fresh_heap_unique_vars = uniq_vars.clone();
        self.known_flat_pod_list_vars.clear();
        self.flat_pod_push_cache.clear();
        self.always_unique_vars = uniq_vars;
        self.always_unique_fields = uniq_fields;
        self.pending_inout_unique_hoists.clear();
        self.stack_promoted_locals.clear();
        self.stack_record_allocas.clear();
        self.stack_cstruct_allocas.clear();
        // Hoist a single `@__tn_rc_ensure_unique` + `@__tn_assume_unique` for non-escaping
        // index-mutated `inout List/Bytes` parameters right after leading pure early-return guards.
        for (pidx, p) in f.params.iter().enumerate() {
            if !p.is_inout
                || !self
                    .interproc_uniqueness
                    .non_escaping_params
                    .contains(&(f.name.clone(), pidx))
            {
                continue;
            }
            let p_base = resolve_alias_ty(&p.ty, self.alias_bases);
            if !matches!(p_base, TypeExpr::Named { ref name, .. } if name == "List" || name == "Bytes")
            {
                continue;
            }
            if !Self::block_rebinds_whole_var(&f.body, &p.name) {
                if let Some(first_mut_idx) =
                    Self::first_inout_list_mutation_stmt(&f.body, &p.name, self.fn_metas)
                {
                    self.pending_inout_unique_hoists
                        .entry(first_mut_idx)
                        .or_default()
                        .push(p.name.clone());
                }
            }
        }
        if let Some(ne) = self.non_escaping_vars.get(&f.name) {
            self.always_unique_vars.extend(ne.iter().cloned());
        }
        self.cur_stack_promotable = self
            .stack_promotable_vars
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_last_use_move_spans = self
            .last_use_move_spans
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_fn_preemptible = llvm_fn_is_preemptible(f);
        if f.attrs.iter().any(|a| a.name == "mem.arena") {
            let am = self.fresh_tmp();
            self.code
                .push_str(&format!("  {} = call i64 @taut_arena_enter()\n", am));
            self.active_arena_mark = Some(am);
        } else {
            self.active_arena_mark = None;
        }
        let skip_trace_attr = f.attrs.iter().any(|a| {
            matches!(a.name.as_str(), "mem.no_heap" | "mem.fip" | "inline")
        });
        self.trace_active = self.enable_trace && !f.name.starts_with("__") && !skip_trace_attr;
        if self.trace_active {
            let fn_p = self.emit_cstr_ptr_i64(&f.name);
            let file_s = self.source_file_for_span(f.span);
            let file_p = self.emit_cstr_ptr_i64(&file_s);
            self.code.push_str(&format!(
                "  call void @taut_trace_push(i64 {}, i64 {}, i64 {})\n",
                fn_p, file_p, f.span.line
            ));
        }
        if f.name == "main" && self.has_drops {
            self.code.push_str("  call void @__taut_init_drops()\n");
        }

        let ret_val = self.lower_block(&f.body, self.fn_returns_rc, f.ret_ty.as_ref())?;
        if !self.terminated {
            if let Some(am) = &self.active_arena_mark {
                self.code
                    .push_str(&format!("  call void @taut_arena_exit(i64 {})\n", am));
            }
            if self.trace_active {
                self.code.push_str("  call void @taut_trace_pop()\n");
            }
            let dbg = self.dbg_suffix(f.body.span);
            self.code.push_str(&format!("  ret i64 {}{}\n", ret_val, dbg));
        }

        let linkage = if f.name == "main" || export_external {
            ""
        } else if self.cross_unit_linkage {
            "hidden "
        } else {
            "internal "
        };
        let mut fn_attrs = String::new();
        for attr in &f.attrs {
            if attr.name == "inline" {
                match attr.args.first().map(|a| &a.value.kind) {
                    Some(ExprKind::Ident(s) | ExprKind::Str(s)) if s == "always" => {
                        fn_attrs.push_str(" alwaysinline");
                    }
                    Some(ExprKind::Ident(s) | ExprKind::Str(s)) if s == "never" => {
                        fn_attrs.push_str(" noinline");
                    }
                    None => fn_attrs.push_str(" alwaysinline"),
                    _ => {}
                }
            } else if attr.name == "cold" {
                fn_attrs.push_str(" cold");
            }
        }
        let sp_dbg = self
            .debug_sp_id
            .map(|id| format!(" !dbg !{}", id))
            .unwrap_or_default();
        if self.debug_sp_id.is_some() {
            // LLVM 22 requires every inlinable `call` inside a `!DISubprogram` function to carry `!dbg !LOC`,
            // otherwise LLVM strips the module's DWARF metadata. Propagate the nearest source `!dbg` location!
            let default_loc = self.dbg_suffix(f.span);
            let mut cur_dbg = default_loc.clone();
            let mut fixed = String::with_capacity(self.code.len() + 256);
            for line in self.code.lines() {
                if let Some(pos) = line.rfind(", !dbg !") {
                    cur_dbg = line[pos..].to_string();
                    fixed.push_str(line);
                } else if line.contains("call ") && !cur_dbg.is_empty() {
                    fixed.push_str(line);
                    fixed.push_str(&cur_dbg);
                } else {
                    fixed.push_str(line);
                }
                fixed.push('\n');
            }
            self.code = fixed;
        }
        let cpu_attr = if self.target_cpu_attr { " #0" } else { "" };
        Ok(format!(
            "define {}i64 @taut_fn_{}({}){}{}{} {{\nentry:\n{}{}}}\n",
            linkage,
            sanitize(&f.name),
            param_list.join(", "),
            fn_attrs,
            cpu_attr,
            sp_dbg,
            self.entry_allocas,
            self.code
        ))
    }

    pub(super) fn emit_sret_pod_fn(
        &mut self,
        f: &FnDecl,
        layout: &LlvmRecordLayout,
    ) -> Result<String, String> {
        let mut param_list = vec!["ptr noalias %__sret_out".to_string()];
        for (i, p) in f.params.iter().enumerate() {
            let pname = format!("%arg_{}", i);
            param_list.push(format!("i64 {}", pname));
            let slot = self.fresh_var_slot(&p.name);
            self.code
                .push_str(&format!("  store i64 {}, ptr {}\n", pname, slot));
            self.var_types.insert(p.name.clone(), p.ty.clone());
            if self.type_is_rc(&p.ty) {
                self.borrowed_rc_vars.insert(p.name.clone());
            }
            if p.is_inout {
                self.inout_vars.insert(p.name.clone());
            }
        }
        self.fn_returns_rc = true;
        self.fn_ret_ty = f.ret_ty.clone();
        self.sret_out = Some(("%__sret_out".to_string(), layout.clone()));
        self.opt_unboxed_ret = false;
        let (uniq_vars, uniq_fields) = collect_always_unique_locals_interproc(
            &f.body,
            self.interproc_uniqueness,
            self.records,
        );
        self.fresh_heap_unique_vars = uniq_vars.clone();
        self.known_flat_pod_list_vars.clear();
        self.flat_pod_push_cache.clear();
        self.always_unique_vars = uniq_vars;
        self.always_unique_fields = uniq_fields;
        self.pending_inout_unique_hoists.clear();
        self.stack_promoted_locals.clear();
        self.stack_record_allocas.clear();
        self.stack_cstruct_allocas.clear();
        if let Some(ne) = self.non_escaping_vars.get(&f.name) {
            self.always_unique_vars.extend(ne.iter().cloned());
        }
        self.cur_stack_promotable = self
            .stack_promotable_vars
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_last_use_move_spans = self
            .last_use_move_spans
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_fn_preemptible = llvm_fn_is_preemptible(f);
        self.active_arena_mark = None;

        let mut synth_stmts = f.body.stmts.clone();
        if let Some(tail) = &f.body.tail {
            synth_stmts.push(Stmt::Return {
                value: Some((**tail).clone()),
                span: f.body.span,
            });
        }
        let synth_body = Block {
            stmts: synth_stmts,
            tail: None,
            span: f.body.span,
        };
        let _ = self.lower_block(&synth_body, false, None)?;
        if !self.terminated {
            for fi in 0..layout.fields.len() {
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr %__sret_out, i64 {}\n  store i64 0, ptr {}, align 8\n",
                    dp, fi, dp
                ));
            }
            self.code.push_str("  ret void\n");
        }
        let fn_attrs = llvm_specialized_fn_attrs(f);
        let cpu_attr = if self.target_cpu_attr { " #0" } else { "" };
        let linkage = if self.cross_unit_linkage { "hidden " } else { "internal " };
        Ok(format!(
            "define {}void @{}({}){}{} {{\nentry:\n{}{}}}\n",
            linkage,
            llvm_sret_symbol(&f.name),
            param_list.join(", "),
            fn_attrs,
            cpu_attr,
            self.entry_allocas,
            self.code
        ))
    }

    pub(super) fn emit_opt_unboxed_fn(&mut self, f: &FnDecl) -> Result<String, String> {
        let mut param_list = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            let pname = format!("%arg_{}", i);
            param_list.push(format!("i64 {}", pname));
            let slot = self.fresh_var_slot(&p.name);
            self.code
                .push_str(&format!("  store i64 {}, ptr {}\n", pname, slot));
            self.var_types.insert(p.name.clone(), p.ty.clone());
            if self.type_is_rc(&p.ty) {
                self.borrowed_rc_vars.insert(p.name.clone());
            }
            if p.is_inout {
                self.inout_vars.insert(p.name.clone());
            }
        }
        self.fn_returns_rc = true;
        self.fn_ret_ty = f.ret_ty.clone();
        self.sret_out = None;
        self.opt_unboxed_ret = true;
        let (uniq_vars, uniq_fields) = collect_always_unique_locals_interproc(
            &f.body,
            self.interproc_uniqueness,
            self.records,
        );
        self.fresh_heap_unique_vars = uniq_vars.clone();
        self.known_flat_pod_list_vars.clear();
        self.flat_pod_push_cache.clear();
        self.always_unique_vars = uniq_vars;
        self.always_unique_fields = uniq_fields;
        self.pending_inout_unique_hoists.clear();
        self.stack_promoted_locals.clear();
        self.stack_record_allocas.clear();
        self.stack_cstruct_allocas.clear();
        if let Some(ne) = self.non_escaping_vars.get(&f.name) {
            self.always_unique_vars.extend(ne.iter().cloned());
        }
        self.cur_stack_promotable = self
            .stack_promotable_vars
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_last_use_move_spans = self
            .last_use_move_spans
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_fn_preemptible = llvm_fn_is_preemptible(f);
        self.active_arena_mark = None;

        let mut synth_stmts = f.body.stmts.clone();
        if let Some(tail) = &f.body.tail {
            synth_stmts.push(Stmt::Return {
                value: Some((**tail).clone()),
                span: f.body.span,
            });
        }
        let synth_body = Block {
            stmts: synth_stmts,
            tail: None,
            span: f.body.span,
        };
        let _ = self.lower_block(&synth_body, false, None)?;
        if !self.terminated {
            self.code
                .push_str("  ret { i1, i64 } { i1 false, i64 0 }\n");
        }
        let fn_attrs = llvm_specialized_fn_attrs(f);
        let cpu_attr = if self.target_cpu_attr { " #0" } else { "" };
        let linkage = if self.cross_unit_linkage { "hidden " } else { "internal " };
        Ok(format!(
            "define {}{{ i1, i64 }} @{}({}){}{} {{\nentry:\n{}{}}}\n",
            linkage,
            llvm_opt_unboxed_symbol(&f.name),
            param_list.join(", "),
            fn_attrs,
            cpu_attr,
            self.entry_allocas,
            self.code
        ))
    }

    pub(super) fn emit_record_parser(
        &mut self,
        rname: &str,
        layout: &LlvmRecordLayout,
    ) -> Result<String, String> {
        let mut param_list = Vec::new();
        for (i, fl) in layout.fields.iter().enumerate() {
            let pname = format!("%arg_{}", i);
            param_list.push(format!("i64 {}", pname));
            let slot = self.fresh_var_slot(&fl.name);
            self.code
                .push_str(&format!("  store i64 {}, ptr {}\n", pname, slot));
            self.var_types.insert(fl.name.clone(), fl.ty.clone());
            if fl.is_rc {
                self.borrowed_rc_vars.insert(fl.name.clone());
            }
        }

        for (idx, fl) in layout.fields.iter().enumerate() {
            for pred in &fl.preds {
                self.self_var = Some(fl.name.clone());
                let mut temps = Vec::new();
                let cv = self.lower_expr_borrowed(pred, &mut temps)?;
                self.flush_temps(&temps);
                self.self_var = None;
                let cond = self.fresh_tmp();
                let fail_l = self.fresh_lbl("pfail");
                let ok_l = self.fresh_lbl("pok");
                self.code.push_str(&format!(
                    "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n",
                    cond, cv, cond, ok_l, fail_l
                ));
                self.code.push_str(&format!("{}:\n", fail_l));
                let eo = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @taut_rc_alloc(i64 {}, i64 1)\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n  ret i64 {}\n",
                    eo, TAG_ERR, eo, idx + 1, eo
                ));
                self.code.push_str(&format!("{}:\n", ok_l));
            }
        }

        let rec_field_names: BTreeSet<String> =
            layout.fields.iter().map(|f| f.name.clone()).collect();
        for wc in &layout.where_clauses {
            let rewritten_wc = crate::rewrite_self_fields_to_idents(wc, &rec_field_names);
            let mut temps = Vec::new();
            let cv = self.lower_expr_borrowed(&rewritten_wc, &mut temps)?;
            self.flush_temps(&temps);
            let cond = self.fresh_tmp();
            let fail_l = self.fresh_lbl("wfail");
            let ok_l = self.fresh_lbl("wok");
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n",
                cond, cv, cond, ok_l, fail_l
            ));
            self.code.push_str(&format!("{}:\n", fail_l));
            let eo = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @taut_rc_alloc(i64 {}, i64 1)\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 99)\n  ret i64 {}\n",
                eo, TAG_ERR, eo, eo
            ));
            self.code.push_str(&format!("{}:\n", ok_l));
        }

        let rec = self.fresh_tmp();
        if !layout.rc_mask_words.is_empty() {
            let gname = self.intern_rcmask_global(&layout.rc_mask_words);
            let bm_ptr = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = ptrtoint ptr @{} to i64\n  {} = call i64 @taut_rc_alloc_overflow(i64 {}, i64 {}, i64 {})\n",
                bm_ptr,
                gname,
                rec,
                layout.tag,
                layout.fields.len(),
                bm_ptr
            ));
        } else {
            self.code.push_str(&format!(
                "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                rec,
                layout.tag,
                layout.fields.len()
            ));
            if layout.rc_mask != 0 {
                self.code.push_str(&format!(
                    "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                    rec, layout.rc_mask
                ));
            }
        }
        for (idx, fl) in layout.fields.iter().enumerate() {
            let slot = self.var_ptrs[&fl.name].clone();
            let mut fv = self.fresh_tmp();
            self.code
                .push_str(&format!("  {} = load i64, ptr {}\n", fv, slot));
            if fl.is_rc {
                let inc = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = call i64 @__tn_rc_inc(i64 {})\n", inc, fv));
                fv = inc;
            }
            self.code.push_str(&format!(
                "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                rec, idx, fv
            ));
        }
        let ok_obj = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 1)\n  call void @__tn_rc_set_rc_mask(i64 {}, i64 1)\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n  ret i64 {}\n",
            ok_obj, TAG_OK, ok_obj, ok_obj, rec, ok_obj
        ));

        let linkage = if self.cross_unit_linkage { "hidden " } else { "internal " };
        Ok(format!(
            "define {}i64 @taut_fn_{}__parse({}) {{\nentry:\n{}{}}}\n",
            linkage,
            sanitize(rname),
            param_list.join(", "),
            self.entry_allocas,
            self.code
        ))
    }

}
