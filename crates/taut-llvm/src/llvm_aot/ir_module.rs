use super::*;

pub fn emit_llvm_ir(program: &Program) -> Result<String, String> {
    emit_llvm_ir_with_build_options(program, &BuildOptions::default())
}

pub fn emit_llvm_ir_with_options(program: &Program, debug_info: bool) -> Result<String, String> {
    let mut opts = BuildOptions::default();
    opts.debug_info = debug_info;
    emit_llvm_ir_with_build_options(program, &opts)
}

pub fn emit_llvm_ir_with_build_options(
    program: &Program,
    opts: &BuildOptions,
) -> Result<String, String> {
    let mut units = emit_llvm_ir_units_with_build_options(program, opts, false)?;
    Ok(units.pop().map(|(_, ir)| ir).unwrap_or_default())
}

pub fn emit_llvm_ir_units_with_build_options(
    program: &Program,
    opts: &BuildOptions,
    split_by_package: bool,
) -> Result<Vec<(u32, String)>, String> {
    let debug_info = opts.debug_info;
    let proved_safe_indices = &opts.proved_safe_indices;
    let proved_no_overflow = &opts.proved_no_overflow;
    let non_escaping_vars = &opts.non_escaping_vars;
    let stack_promotable_vars = &opts.stack_promotable_vars;
    let last_use_move_spans = &opts.last_use_move_spans;
    let checked_overflow = opts.checked_overflow;
    let target_triple = opts.target_triple.as_deref();
    let prepared = crate::lower_interfaces::prepare_program_for_codegen_with(
        program,
        crate::gpu_shader::inline_embedded_gpu_shaders,
    )?;
    let program = &prepared.program;
    let layout_engine = LayoutEngine::from_program(program);
    let vtable_ifaces: BTreeMap<String, String> = prepared
        .vtables
        .iter()
        .map(|v| (v.sym_name.clone(), v.interface.clone()))
        .collect();
    let dyn_interfaces = &prepared.dyn_interfaces;
    let mut alias_preds: BTreeMap<String, Expr> = BTreeMap::new();
    let mut alias_bases: BTreeMap<String, TypeExpr> = BTreeMap::new();
    for item in &program.items {
        if let Item::TypeAlias(ta) = item {
            alias_bases.insert(ta.name.clone(), ta.base.clone());
            if let Some(p) = &ta.predicate {
                alias_preds.insert(ta.name.clone(), p.clone());
            }
        }
    }

    let record_names: BTreeSet<String> = program
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Record(r) if r.type_params.is_empty() => Some(r.name.clone()),
            Item::Union(u) => Some(u.name.clone()),
            _ => None,
        })
        .collect();
    let enum_names: BTreeSet<String> = program
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Enum(e) => Some(e.name.clone()),
            _ => None,
        })
        .collect();

    let mut records: BTreeMap<String, LlvmRecordLayout> = BTreeMap::new();
    let mut field_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut enum_tags: BTreeMap<String, i64> = BTreeMap::new();
    let mut enum_variants: BTreeMap<String, LlvmEnumVariantLayout> = BTreeMap::new();
    let mut extern_fns: BTreeMap<String, ExternFnDecl> = BTreeMap::new();
    enum_tags.insert("Err".into(), TAG_ERR);
    enum_tags.insert("Ok".into(), TAG_OK);
    enum_tags.insert("None".into(), TAG_NONE);
    enum_tags.insert("Some".into(), TAG_SOME);

    let drop_types: BTreeSet<String> = prepared
        .drop_impls
        .iter()
        .map(|d| d.target_type.clone())
        .collect();
    let mut next_rec_tag = TAG_RECORD_BASE;
    let mut next_enum_tag = TAG_ENUM_BASE;
    for item in &program.items {
        match item {
            Item::Record(r) if r.type_params.is_empty() => {
                let c_layout = if is_c_layout_attrs(&r.attrs) {
                    layout_engine.struct_layout(&r.name)
                } else {
                    None
                };
                let mut fields = Vec::new();
                let mut rc_mask = 0u64;
                let mut rc_indices: Vec<usize> = Vec::new();
                for (idx, f) in r.fields.iter().enumerate() {
                    let tname = f.ty.display_name();
                    let mut preds = Vec::new();
                    if let Some(ap) = alias_preds.get(&tname) {
                        preds.push(ap.clone());
                    }
                    if let Some(fp) = &f.predicate {
                        preds.push(fp.clone());
                    }
                    let is_rc = c_layout.is_none()
                        && is_rc_type_expr(&f.ty, &alias_bases, &record_names, &enum_names);
                    if is_rc {
                        rc_indices.push(idx);
                        if idx < 64 {
                            rc_mask |= 1u64 << idx;
                        }
                    }
                    fields.push(LlvmFieldLayout {
                        name: f.name.clone(),
                        ty: f.ty.clone(),
                        preds,
                        is_rc,
                    });
                    field_to_idx.entry(f.name.clone()).or_insert(idx);
                }
                let has_overflow = rc_indices.iter().any(|&i| i >= 64);
                let rc_mask_words = if has_overflow {
                    let num_words = r.fields.len().div_ceil(64).max(1);
                    let mut words = vec![0u64; num_words];
                    for idx in rc_indices {
                        words[idx >> 6] |= 1u64 << (idx & 63);
                    }
                    words
                } else {
                    Vec::new()
                };
                records.insert(
                    r.name.clone(),
                    LlvmRecordLayout {
                        tag: next_rec_tag,
                        fields,
                        rc_mask: if has_overflow {
                            RC_MASK_OVERFLOW as i64
                        } else {
                            rc_mask as i64
                        },
                        rc_mask_words,
                        where_clauses: r.where_clauses.clone(),
                        c_layout,
                        has_drop: drop_types.contains(&r.name),
                    },
                );
                next_rec_tag += 1;
            }
            Item::Union(u) => {
                let c_layout = layout_engine.union_layout(&u.name);
                let mut fields = Vec::new();
                for (idx, f) in u.fields.iter().enumerate() {
                    fields.push(LlvmFieldLayout {
                        name: f.name.clone(),
                        ty: f.ty.clone(),
                        preds: Vec::new(),
                        is_rc: false,
                    });
                    field_to_idx.entry(f.name.clone()).or_insert(idx);
                }
                records.insert(
                    u.name.clone(),
                    LlvmRecordLayout {
                        tag: TAG_CSTRUCT,
                        fields,
                        rc_mask: 0,
                        rc_mask_words: Vec::new(),
                        where_clauses: Vec::new(),
                        c_layout,
                        has_drop: false,
                    },
                );
            }
            Item::ExternFn(ef) => {
                extern_fns.insert(ef.name.clone(), ef.clone());
            }
            Item::Enum(e) => {
                for v in &e.variants {
                    let payload_tys: Vec<TypeExpr> =
                        v.fields.iter().map(|f| f.ty.clone()).collect();
                    let vl = LlvmEnumVariantLayout {
                        enum_name: e.name.clone(),
                        payload_tys,
                    };
                    enum_tags.insert(v.name.clone(), next_enum_tag);
                    enum_tags.insert(format!("{}.{}", e.name, v.name), next_enum_tag);
                    enum_variants.insert(v.name.clone(), vl.clone());
                    enum_variants.insert(format!("{}.{}", e.name, v.name), vl);
                    next_enum_tag += 1;
                }
            }
            _ => {}
        }
    }

    let sync_fns: Vec<&FnDecl> = program
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if !f.is_async && f.type_params.is_empty() => Some(f),
            _ => None,
        })
        .collect();
    let async_fns: Vec<&FnDecl> = program
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.is_async && f.type_params.is_empty() => Some(f),
            _ => None,
        })
        .collect();

    let mut fn_metas: BTreeMap<String, LlvmFnMeta> = BTreeMap::new();
    let mut syscall_map: BTreeMap<String, &'static str> = BTreeMap::new();
    for spec in CORE_SYSCALLS {
        syscall_map.insert(spec.taut_name.to_string(), spec.c_symbol);
        fn_metas.insert(
            spec.taut_name.to_string(),
            LlvmFnMeta {
                params_inout: vec![false; spec.arity],
                param_tys: vec![named_ty("Any"); spec.arity],
                ret_ty: Some(parse_syscall_ret_ty(spec.ret_ty)),
                returns_rc: spec.returns_rc,
            },
        );
    }
    let c_abi_arch = CAbiArch::from_triple(target_triple);
    for (ename, ef) in &extern_fns {
        let ret_is_cstruct = ef
            .ret_ty
            .as_ref()
            .is_some_and(|rt| c_struct_layout_of_ty(rt, &alias_bases, &records).is_some());
        fn_metas.insert(
            ename.clone(),
            LlvmFnMeta {
                params_inout: vec![false; ef.params.len()],
                param_tys: ef.params.iter().map(|p| p.ty.clone()).collect(),
                ret_ty: ef.ret_ty.clone(),
                returns_rc: ret_is_cstruct,
            },
        );
    }
    for f in &sync_fns {
        fn_metas.insert(
            f.name.clone(),
            LlvmFnMeta {
                params_inout: f.params.iter().map(|p| p.is_inout).collect(),
                param_tys: f.params.iter().map(|p| p.ty.clone()).collect(),
                ret_ty: f.ret_ty.clone(),
                returns_rc: f.ret_ty.as_ref().is_some_and(|t| {
                    is_rc_type_expr(t, &alias_bases, &record_names, &enum_names)
                }),
            },
        );
    }
    for f in &async_fns {
        fn_metas.insert(
            f.name.clone(),
            LlvmFnMeta {
                params_inout: vec![false; f.params.len()],
                param_tys: f.params.iter().map(|p| p.ty.clone()).collect(),
                ret_ty: f.ret_ty.clone(),
                returns_rc: true,
            },
        );
    }
    for (rname, layout) in &records {
        if !layout.fields.is_empty() && layout.c_layout.is_none() {
            fn_metas.insert(
                format!("{}__parse", rname),
                LlvmFnMeta {
                    params_inout: vec![false; layout.fields.len()],
                    param_tys: layout.fields.iter().map(|f| f.ty.clone()).collect(),
                    ret_ty: Some(generic_ty("Result", vec![named_ty(rname), named_ty("Int")])),
                    returns_rc: true,
                },
            );
        }
    }

    let mut string_globals: Vec<(String, String)> = Vec::new();
    let mut string_intern: BTreeMap<String, String> = BTreeMap::new();
    let mut unit_enum_tags: BTreeSet<i64> = BTreeSet::new();
    let mut fn_defs = String::new();

    // DWARF debug info metadata builder (allocated IDs >= 100 so TBAA !0..!10 stay untouched!)
    let mut next_md_id: u32 = 110;
    let mut dbg_files: Vec<(u32, String, String)> = Vec::new();
    if debug_info {
        let files = if program.source_files.is_empty() {
            vec!["main.taut".to_string()]
        } else {
            program.source_files.clone()
        };
        for fpath in files {
            let p = Path::new(&fpath);
            let fname = p
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| fpath.clone());
            let dir = p
                .parent()
                .map(|d| d.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| ".".to_string());
            let fid = next_md_id;
            next_md_id += 1;
            dbg_files.push((fid, fname, dir));
        }
    }
    let dbg_unit_md_start = next_md_id;

    let mut drop_registrations: Vec<(i64, String, bool)> = Vec::new();
    let mut drop_tags: BTreeSet<i64> = BTreeSet::new();
    for ds in &prepared.drop_impls {
        if !fn_metas.contains_key(&ds.fn_name) {
            continue;
        }
        if let Some(rl) = records.get(&ds.target_type) {
            if rl.c_layout.is_none() {
                drop_tags.insert(rl.tag);
                drop_registrations.push((rl.tag, ds.fn_name.clone(), ds.is_inout_self));
            }
        }
        for (vname, vl) in &enum_variants {
            if !vname.contains('.') && vl.enum_name == ds.target_type {
                if let Some(&vtag) = enum_tags.get(vname) {
                    drop_tags.insert(vtag);
                    drop_registrations.push((vtag, ds.fn_name.clone(), ds.is_inout_self));
                }
            }
        }
    }

    // Module-level value-layout analysis:
    // 1. `non_escaping_pod_params`: `(fn_name, param_idx)` where a POD record param is ONLY read via `.field`.
    // 2. `sret_pod_fns`: functions returning a small POD record (1..=8 scalar fields) eligible for zero-alloc `__sret`.
    // 3. `opt_unboxed_fns`: functions returning `Option[Scalar]` eligible for zero-alloc `{ i1, i64 }` `__opt_unboxed`.
    // 4. `opt_unboxed_methods`: resolved `Option[Scalar]` functions whose AST body is proven equivalent to
    //    `is_some`, `is_none`, or `unwrap_or` (never matched by symbol name alone).
    let mut non_escaping_pod_params: BTreeSet<(String, usize)> = BTreeSet::new();
    let mut sret_pod_fns: BTreeMap<String, LlvmRecordLayout> = BTreeMap::new();
    let mut opt_unboxed_fns: BTreeSet<String> = BTreeSet::new();
    let mut opt_unboxed_methods: BTreeMap<String, OptUnboxedMethodKind> = BTreeMap::new();
    for f in &sync_fns {
        for (pidx, p) in f.params.iter().enumerate() {
            if !p.is_inout
                && pod_record_layout_of_ty(&p.ty, &alias_bases, &records).is_some()
                && param_only_used_for_field_reads(&p.name, &f.body)
            {
                non_escaping_pod_params.insert((f.name.clone(), pidx));
            }
        }
        if f.name != "main"
            && f.type_params.is_empty()
            && extract_export_name(&f.attrs, &f.name).is_none()
            && !f.attrs.iter().any(|a| a.name == "mem.arena")
        {
            if let Some(rt) = &f.ret_ty {
                if let Some(lay) = pod_record_layout_of_ty(rt, &alias_bases, &records) {
                    sret_pod_fns.insert(f.name.clone(), lay);
                } else if option_scalar_elem_ty(rt, &alias_bases, &record_names, &enum_names).is_some()
                {
                    opt_unboxed_fns.insert(f.name.clone());
                }
            }
        }
        if let Some(kind) =
            classify_opt_unboxed_method(f, &alias_bases, &record_names, &enum_names)
        {
            opt_unboxed_methods.insert(f.name.clone(), kind);
        }
    }

    struct IrUnitAcc {
        fn_defs: String,
        string_globals: Vec<(String, String)>,
        string_intern: BTreeMap<String, String>,
        unit_enum_tags: BTreeSet<i64>,
        rcmask_globals: Vec<(String, Vec<u64>)>,
        dbg_subprograms: Vec<(u32, String, String, u32, u32)>,
        dbg_locs: Vec<(u32, u32, u32, u32)>,
        next_md_id: u32,
    }

    let pkg_of_fn = |f: &FnDecl| -> u32 {
        program
            .file_packages
            .get(f.span.file_id as usize)
            .copied()
            .unwrap_or(0)
    };
    let mut distinct_pkgs: BTreeSet<u32> = BTreeSet::new();
    if split_by_package {
        for f in &sync_fns {
            distinct_pkgs.insert(pkg_of_fn(f));
        }
        for f in &async_fns {
            distinct_pkgs.insert(pkg_of_fn(f));
        }
    }
    let multi_unit = split_by_package && distinct_pkgs.len() >= 2;
    let root_pkg_id = if multi_unit {
        sync_fns
            .iter()
            .find(|f| f.name == "main")
            .map(|f| pkg_of_fn(f))
            .or_else(|| distinct_pkgs.iter().next_back().copied())
            .unwrap_or(0)
    } else {
        0
    };
    let mut units: BTreeMap<u32, IrUnitAcc> = BTreeMap::new();
    fn get_unit<'a>(
        units: &'a mut BTreeMap<u32, IrUnitAcc>,
        pkg_id: u32,
        md_start: u32,
    ) -> &'a mut IrUnitAcc {
        units.entry(pkg_id).or_insert_with(|| IrUnitAcc {
            fn_defs: String::new(),
            string_globals: Vec::new(),
            string_intern: BTreeMap::new(),
            unit_enum_tags: BTreeSet::new(),
            rcmask_globals: Vec::new(),
            dbg_subprograms: Vec::new(),
            dbg_locs: Vec::new(),
            next_md_id: md_start,
        })
    }
    let _ = get_unit(&mut units, root_pkg_id, dbg_unit_md_start);
    // Keep unused single-unit scratch vars eliminated cleanly
    let _ = (&mut fn_defs, &mut string_globals, &mut string_intern, &mut unit_enum_tags);

    let is_bare_target = opts.output_kind == OutputKind::Object
        || opts
            .resolved_target
            .as_ref()
            .is_some_and(|t| t.freestanding || t.is_wasm());
    let enable_trace_flag = !is_bare_target
        && !opts.optimize_size
        && !matches!(opts.opt_level.as_str(), "O3" | "-O3" | "Os" | "-Os" | "Oz" | "-Oz")
        || (!is_bare_target && debug_info);

    for f in &sync_fns {
        let uid = if multi_unit { pkg_of_fn(f) } else { 0 };
        let spfx = if multi_unit {
            format!(".u{}.str.", uid)
        } else {
            ".str.".to_string()
        };
        let acc = get_unit(&mut units, uid, dbg_unit_md_start);
        let sp_id = if debug_info {
            let id = acc.next_md_id;
            acc.next_md_id += 1;
            let file_md = dbg_files
                .get(f.span.file_id as usize)
                .or_else(|| dbg_files.first())
                .map(|(id, _, _)| *id)
                .unwrap_or(110);
            let line = f.span.line.max(1) as u32;
            acc.dbg_subprograms.push((
                id,
                f.name.clone(),
                format!("taut_fn_{}", sanitize(&f.name)),
                file_md,
                line,
            ));
            Some(id)
        } else {
            None
        };
        let mut cg = LlvmFnGen::new(
            &alias_bases,
            &records,
            &record_names,
            &enum_names,
            &field_to_idx,
            &enum_tags,
            &enum_variants,
            &fn_metas,
            &syscall_map,
            &layout_engine,
            &extern_fns,
            dyn_interfaces,
            &vtable_ifaces,
            proved_safe_indices,
            proved_no_overflow,
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            &non_escaping_pod_params,
            &sret_pod_fns,
            &opt_unboxed_fns,
            &opt_unboxed_methods,
            checked_overflow,
            &mut acc.string_globals,
            &mut acc.string_intern,
            &mut acc.unit_enum_tags,
            &mut acc.rcmask_globals,
            sp_id,
            &mut acc.dbg_locs,
            &mut acc.next_md_id,
        );
        cg.source_files = &program.source_files;
        cg.drop_tags = &drop_tags;
        cg.has_drops = !drop_registrations.is_empty();
        cg.c_abi_arch = c_abi_arch;
        cg.cross_unit_linkage = multi_unit;
        cg.string_prefix = spfx.clone();
        cg.enable_trace = enable_trace_flag;
        let is_user_pub_method = f.is_pub
            && f.name.starts_with("__m__")
            && (f.span.file_id == 0
                || program.file_packages.get(f.span.file_id as usize).copied() == Some(1)
                || program
                    .source_files
                    .get(f.span.file_id as usize)
                    .is_some_and(|p| !p.contains("/std/") && !p.starts_with("std/")));
        acc.fn_defs.push_str(&cg.emit_sync_fn(f, is_user_pub_method)?);
        acc.fn_defs.push('\n');
        if let Some(sret_lay) = sret_pod_fns.get(&f.name).cloned() {
            let mut cg_sret = LlvmFnGen::new(
                &alias_bases,
                &records,
                &record_names,
                &enum_names,
                &field_to_idx,
                &enum_tags,
                &enum_variants,
                &fn_metas,
                &syscall_map,
                &layout_engine,
                &extern_fns,
                dyn_interfaces,
                &vtable_ifaces,
                proved_safe_indices,
                proved_no_overflow,
                non_escaping_vars,
                stack_promotable_vars,
                last_use_move_spans,
                &non_escaping_pod_params,
                &sret_pod_fns,
                &opt_unboxed_fns,
                &opt_unboxed_methods,
                checked_overflow,
                &mut acc.string_globals,
                &mut acc.string_intern,
                &mut acc.unit_enum_tags,
            &mut acc.rcmask_globals,
                None,
                &mut acc.dbg_locs,
                &mut acc.next_md_id,
            );
            cg_sret.drop_tags = &drop_tags;
            cg_sret.c_abi_arch = c_abi_arch;
            cg_sret.cross_unit_linkage = multi_unit;
            cg_sret.string_prefix = spfx.clone();
            acc.fn_defs.push_str(&cg_sret.emit_sret_pod_fn(f, &sret_lay)?);
            acc.fn_defs.push('\n');
        }
        if opt_unboxed_fns.contains(&f.name) {
            let mut cg_opt = LlvmFnGen::new(
                &alias_bases,
                &records,
                &record_names,
                &enum_names,
                &field_to_idx,
                &enum_tags,
                &enum_variants,
                &fn_metas,
                &syscall_map,
                &layout_engine,
                &extern_fns,
                dyn_interfaces,
                &vtable_ifaces,
                proved_safe_indices,
                proved_no_overflow,
                non_escaping_vars,
                stack_promotable_vars,
                last_use_move_spans,
                &non_escaping_pod_params,
                &sret_pod_fns,
                &opt_unboxed_fns,
                &opt_unboxed_methods,
                checked_overflow,
                &mut acc.string_globals,
                &mut acc.string_intern,
                &mut acc.unit_enum_tags,
            &mut acc.rcmask_globals,
                None,
                &mut acc.dbg_locs,
                &mut acc.next_md_id,
            );
            cg_opt.drop_tags = &drop_tags;
            cg_opt.c_abi_arch = c_abi_arch;
            cg_opt.cross_unit_linkage = multi_unit;
            cg_opt.string_prefix = spfx.clone();
            acc.fn_defs.push_str(&cg_opt.emit_opt_unboxed_fn(f)?);
            acc.fn_defs.push('\n');
        }
        if let Some(cname) = extract_export_name(&f.attrs, &f.name) {
            acc.fn_defs.push_str(&emit_c_abi_wrapper(
                f,
                &cname,
                "",
                c_abi_arch,
                &alias_bases,
                &records,
                !drop_registrations.is_empty(),
            ));
            acc.fn_defs.push('\n');
        }
        if prepared.c_callbacks.contains(&f.name) {
            let ccb_sym = format!("__taut_ccb_{}", sanitize(&f.name));
            let ccb_link = if multi_unit { "hidden " } else { "internal " };
            acc.fn_defs.push_str(&emit_c_abi_wrapper(
                f,
                &ccb_sym,
                ccb_link,
                c_abi_arch,
                &alias_bases,
                &records,
                false,
            ));
            acc.fn_defs.push('\n');
        }
    }

    for (rname, layout) in &records {
        if layout.fields.is_empty() || layout.c_layout.is_some() {
            continue;
        }
        let acc = get_unit(&mut units, root_pkg_id, dbg_unit_md_start);
        let spfx = if multi_unit {
            format!(".u{}.str.", root_pkg_id)
        } else {
            ".str.".to_string()
        };
        let mut cg = LlvmFnGen::new(
            &alias_bases,
            &records,
            &record_names,
            &enum_names,
            &field_to_idx,
            &enum_tags,
            &enum_variants,
            &fn_metas,
            &syscall_map,
            &layout_engine,
            &extern_fns,
            dyn_interfaces,
            &vtable_ifaces,
            proved_safe_indices,
            proved_no_overflow,
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            &non_escaping_pod_params,
            &sret_pod_fns,
            &opt_unboxed_fns,
            &opt_unboxed_methods,
            checked_overflow,
            &mut acc.string_globals,
            &mut acc.string_intern,
            &mut acc.unit_enum_tags,
            &mut acc.rcmask_globals,
            None,
            &mut acc.dbg_locs,
            &mut acc.next_md_id,
        );
        cg.drop_tags = &drop_tags;
        cg.c_abi_arch = c_abi_arch;
        cg.cross_unit_linkage = multi_unit;
        cg.string_prefix = spfx;
        acc.fn_defs.push_str(&cg.emit_record_parser(rname, layout)?);
        acc.fn_defs.push('\n');
    }

    for f in &async_fns {
        let uid = if multi_unit { pkg_of_fn(f) } else { 0 };
        let spfx = if multi_unit {
            format!(".u{}.str.", uid)
        } else {
            ".str.".to_string()
        };
        let acc = get_unit(&mut units, uid, dbg_unit_md_start);
        let mut cg = LlvmFnGen::new(
            &alias_bases,
            &records,
            &record_names,
            &enum_names,
            &field_to_idx,
            &enum_tags,
            &enum_variants,
            &fn_metas,
            &syscall_map,
            &layout_engine,
            &extern_fns,
            dyn_interfaces,
            &vtable_ifaces,
            proved_safe_indices,
            proved_no_overflow,
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            &non_escaping_pod_params,
            &sret_pod_fns,
            &opt_unboxed_fns,
            &opt_unboxed_methods,
            checked_overflow,
            &mut acc.string_globals,
            &mut acc.string_intern,
            &mut acc.unit_enum_tags,
            &mut acc.rcmask_globals,
            None,
            &mut acc.dbg_locs,
            &mut acc.next_md_id,
        );
        cg.drop_tags = &drop_tags;
        cg.has_drops = !drop_registrations.is_empty();
        cg.c_abi_arch = c_abi_arch;
        cg.cross_unit_linkage = multi_unit;
        cg.string_prefix = spfx;
        acc.fn_defs.push_str(&cg.emit_async_fn(f)?);
        acc.fn_defs.push('\n');
    }

    let uses_sync = units.values().any(|u| ir_uses_sync_runtime(&u.fn_defs));

    let mut root_extra_defs = String::new();
    for vt in &prepared.vtables {
        let entries: Vec<String> = vt
            .fn_names
            .iter()
            .map(|fn_name| format!("ptr @taut_fn_{}", sanitize(fn_name)))
            .collect();
        let vt_link = if multi_unit { "hidden" } else { "private" };
        root_extra_defs.push_str(&format!(
            "@{} = {} constant [{} x ptr] [{}]\n",
            sanitize(&vt.sym_name),
            vt_link,
            entries.len(),
            entries.join(", ")
        ));
    }
    if !prepared.vtables.is_empty() {
        root_extra_defs.push('\n');
    }
    if !drop_registrations.is_empty() {
        let drop_link = if multi_unit { "hidden" } else { "internal" };
        root_extra_defs.push_str(&format!("define {} void @__taut_init_drops() {{\nentry:\n", drop_link));
        for (i, (tag, fn_name, is_inout)) in drop_registrations.iter().enumerate() {
            let ptmp = format!("%dp{}", i);
            root_extra_defs.push_str(&format!(
                "  {} = ptrtoint ptr @taut_fn_{} to i64\n",
                ptmp,
                sanitize(fn_name)
            ));
            root_extra_defs.push_str(&format!(
                "  call void @taut_rc_register_drop(i64 {}, i64 {}, i64 {})\n",
                tag,
                ptmp,
                if *is_inout { 1 } else { 0 }
            ));
        }
        root_extra_defs.push_str("  ret void\n}\n\n");
    }

    let mut all_sym_decls: BTreeMap<String, String> = BTreeMap::new();
    let mut unit_defined_syms: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    if multi_unit {
        for (&uid, acc) in &units {
            let mut defs = BTreeSet::new();
            for (sym, decl) in extract_sym_decls_from_ir(&acc.fn_defs) {
                defs.insert(sym.clone());
                all_sym_decls.entry(sym).or_insert(decl);
            }
            if uid == root_pkg_id {
                for (sym, decl) in extract_sym_decls_from_ir(&root_extra_defs) {
                    defs.insert(sym.clone());
                    all_sym_decls.entry(sym).or_insert(decl);
                }
            }
            unit_defined_syms.insert(uid, defs);
        }
    }

    let optional_intrinsics: &[(&str, &str)] = &[
        ("@llvm.ctlz.i64", "declare i64 @llvm.ctlz.i64(i64, i1)\n"),
        ("@llvm.cttz.i64", "declare i64 @llvm.cttz.i64(i64, i1)\n"),
        ("@llvm.ctpop.i64", "declare i64 @llvm.ctpop.i64(i64)\n"),
        ("@llvm.bswap.i16", "declare i16 @llvm.bswap.i16(i16)\n"),
        ("@llvm.bswap.i32", "declare i32 @llvm.bswap.i32(i32)\n"),
        ("@llvm.bswap.i64", "declare i64 @llvm.bswap.i64(i64)\n"),
        ("@llvm.fshl.i64", "declare i64 @llvm.fshl.i64(i64, i64, i64)\n"),
        ("@llvm.fshr.i64", "declare i64 @llvm.fshr.i64(i64, i64, i64)\n"),
        ("@llvm.sadd.sat.i8", "declare i8 @llvm.sadd.sat.i8(i8, i8)\n"),
        ("@llvm.uadd.sat.i8", "declare i8 @llvm.uadd.sat.i8(i8, i8)\n"),
        ("@llvm.ssub.sat.i8", "declare i8 @llvm.ssub.sat.i8(i8, i8)\n"),
        ("@llvm.usub.sat.i8", "declare i8 @llvm.usub.sat.i8(i8, i8)\n"),
        ("@llvm.sadd.sat.i16", "declare i16 @llvm.sadd.sat.i16(i16, i16)\n"),
        ("@llvm.uadd.sat.i16", "declare i16 @llvm.uadd.sat.i16(i16, i16)\n"),
        ("@llvm.ssub.sat.i16", "declare i16 @llvm.ssub.sat.i16(i16, i16)\n"),
        ("@llvm.usub.sat.i16", "declare i16 @llvm.usub.sat.i16(i16, i16)\n"),
        ("@llvm.sadd.sat.i32", "declare i32 @llvm.sadd.sat.i32(i32, i32)\n"),
        ("@llvm.uadd.sat.i32", "declare i32 @llvm.uadd.sat.i32(i32, i32)\n"),
        ("@llvm.ssub.sat.i32", "declare i32 @llvm.ssub.sat.i32(i32, i32)\n"),
        ("@llvm.usub.sat.i32", "declare i32 @llvm.usub.sat.i32(i32, i32)\n"),
        ("@llvm.sadd.sat.i64", "declare i64 @llvm.sadd.sat.i64(i64, i64)\n"),
        ("@llvm.uadd.sat.i64", "declare i64 @llvm.uadd.sat.i64(i64, i64)\n"),
        ("@llvm.ssub.sat.i64", "declare i64 @llvm.ssub.sat.i64(i64, i64)\n"),
        ("@llvm.usub.sat.i64", "declare i64 @llvm.usub.sat.i64(i64, i64)\n"),
        ("@llvm.fma.v4f32", "declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)\n"),
        ("@llvm.fma.v4f64", "declare <4 x double> @llvm.fma.v4f64(<4 x double>, <4 x double>, <4 x double>)\n"),
        ("@llvm.minnum.v4f32", "declare <4 x float> @llvm.minnum.v4f32(<4 x float>, <4 x float>)\n"),
        ("@llvm.maxnum.v4f32", "declare <4 x float> @llvm.maxnum.v4f32(<4 x float>, <4 x float>)\n"),
        ("@llvm.minnum.v4f64", "declare <4 x double> @llvm.minnum.v4f64(<4 x double>, <4 x double>)\n"),
        ("@llvm.maxnum.v4f64", "declare <4 x double> @llvm.maxnum.v4f64(<4 x double>, <4 x double>)\n"),
        ("@llvm.vector.reduce.fadd.v4f32", "declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>)\n"),
        ("@llvm.vector.reduce.fadd.v4f64", "declare double @llvm.vector.reduce.fadd.v4f64(double, <4 x double>)\n"),
        ("@llvm.vector.reduce.add.v4i32", "declare i32 @llvm.vector.reduce.add.v4i32(<4 x i32>)\n"),
        ("@llvm.vector.reduce.add.v4i64", "declare i64 @llvm.vector.reduce.add.v4i64(<4 x i64>)\n"),
        ("@llvm.sadd.with.overflow.i64", "declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)\n"),
        ("@llvm.ssub.with.overflow.i64", "declare { i64, i1 } @llvm.ssub.with.overflow.i64(i64, i64)\n"),
        ("@llvm.smul.with.overflow.i64", "declare { i64, i1 } @llvm.smul.with.overflow.i64(i64, i64)\n"),
        ("@llvm.vector.reduce.add.v16i8", "declare i8 @llvm.vector.reduce.add.v16i8(<16 x i8>)\n"),
    ];

    let mut out_units: Vec<(u32, String)> = Vec::with_capacity(units.len());
    for (uid, acc) in units {
        let mut ir = String::new();
        ir.push_str("; Generated by Taut LLVM 22 AOT Release Backend\n");
        if let Some(triple) = target_triple {
            ir.push_str(&format!("target triple = \"{}\"\n", triple));
        }
        ir.push('\n');
        ir.push_str("declare void @llvm.assume(i1)\n");
        ir.push_str("declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n");
        ir.push_str("declare i32 @memcmp(ptr, ptr, i64)\n");
        for (needle, decl) in optional_intrinsics {
            if acc.fn_defs.contains(needle) {
                ir.push_str(decl);
            }
        }
        ir.push_str("declare void @taut_rt_assert_fail(i64) cold\n");
        ir.push_str("declare void @taut_rt_overflow_trap(i64) cold\n");
        ir.push_str("declare i64 @taut_rt_panic(i64, i64, i64) cold\n");
        ir.push_str("declare void @taut_trace_push(i64, i64, i64)\n");
        ir.push_str("declare void @taut_trace_pop()\n");
        ir.push_str("declare i64 @taut_rt_print_int(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_float(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_bool(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_text(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_int_part(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_float_part(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_bool_part(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_text_part(i64)\n");
        ir.push_str("declare i64 @taut_rc_alloc(i64, i64)\n");
        ir.push_str("declare i64 @taut_rc_alloc_overflow(i64, i64, i64)\n");
        ir.push_str("declare void @taut_rc_set_rc_mask(i64, i64)\n");
        ir.push_str("declare i64 @taut_rc_inc(i64)\n");
        ir.push_str("declare void @taut_rc_dec(i64)\n");
        ir.push_str("declare void @taut_rc_free_obj(i64) cold\n");
        ir.push_str("declare i64 @taut_rc_ensure_unique(i64) cold\n");
        ir.push_str("declare i64 @taut_rc_get_field(i64, i64)\n");
        ir.push_str("declare void @taut_rc_set_field(i64, i64, i64)\n");
        ir.push_str("declare void @taut_rc_set_field_raw(i64, i64, i64)\n");
        ir.push_str("declare i64 @taut_rc_get_tag(i64)\n");
        ir.push_str("declare i64 @taut_rc_get_len(i64)\n");
        ir.push_str("declare void @taut_rc_register_drop(i64, i64, i64)\n");
        ir.push_str("declare i64 @taut_text_new(i64, i64)\n");
        ir.push_str("declare i64 @taut_text_eq(i64, i64)\n");
        ir.push_str("declare i64 @taut_list_push(i64, i64) cold\n");
        ir.push_str("declare i64 @taut_list_filled(i64, i64, i64)\n");
        ir.push_str("declare i64 @taut_flat_list_filled(i64, i64, ptr)\n");
        ir.push_str("declare i64 @taut_flat_list_push(i64, i64, ptr) cold\n");
        ir.push_str("declare i64 @taut_flat_pod_list_filled(i64, i64, ptr)\n");
        ir.push_str("declare i64 @taut_flat_pod_list_push(i64, i64, ptr) cold\n");
        ir.push_str("declare i64 @taut_arena_enter()\n");
        ir.push_str("declare void @taut_arena_exit(i64)\n");
        ir.push_str("declare i64 @taut_list_pop_shrink(i64) cold\n");
        ir.push_str("declare i64 @taut_async_frame_alloc(i64, i64)\n");
        ir.push_str("declare i64 @taut_async_frame_alloc_overflow(i64, i64, i64)\n");
        ir.push_str("declare i64 @taut_async_yield_create(i64)\n");
        ir.push_str("declare i64 @taut_async_poll_frame(i64)\n");
        ir.push_str("declare i64 @taut_async_block_on(i64)\n");
        ir.push_str("declare i64 @taut_async_take_result(i64)\n");
        ir.push_str("declare i64 @taut_async_wait_hint(i64)\n");
        ir.push_str("declare i64 @taut_cstruct_alloc(i64)\n");
        ir.push_str("declare i64 @taut_cstruct_data_ptr(i64)\n");
        if acc.fn_defs.contains("@taut_preempt_flag") {
            ir.push_str("@taut_preempt_flag = external global i32\n");
            ir.push_str("declare void @taut_sched_preempt_point() cold\n");
        }
        if acc.fn_defs.contains("@taut_sched_spawn_owned") {
            ir.push_str("declare i64 @taut_sched_spawn_owned(i64)\n");
        }
        for spec in CORE_SYSCALLS {
            let params = vec!["i64"; spec.arity].join(", ");
            ir.push_str(&format!("declare i64 @{}({})\n", spec.c_symbol, params));
        }
        for ef in extern_fns.values() {
            let (ret_llvm, ptypes) = llvm_c_decl_sig(
                &ef.params,
                ef.ret_ty.as_ref(),
                ef.is_variadic,
                c_abi_arch,
                &alias_bases,
                &records,
            );
            ir.push_str(&format!(
                "declare {} @{}({})\n",
                ret_llvm,
                ef.name,
                ptypes.join(", ")
            ));
        }
        if multi_unit {
            let defined = unit_defined_syms.get(&uid);
            let combined_ref = if uid == root_pkg_id {
                format!("{}\n{}", acc.fn_defs, root_extra_defs)
            } else {
                acc.fn_defs.clone()
            };
            for (sym, decl_line) in &all_sym_decls {
                if !defined.is_some_and(|d| d.contains(sym)) && ir_mentions_sym(&combined_ref, sym) {
                    ir.push_str(decl_line);
                }
            }
        }
        if uses_sync {
            ir.push_str(TAUT_ATOMIC_RC_IR_HELPERS);
        } else {
            ir.push_str(TAUT_NONATOMIC_RC_IR_HELPERS);
        }
        ir.push_str(TAUT_INLINE_IR_HELPERS);
        ir.push('\n');

        for (gname, text) in &acc.string_globals {
            let blen = text.len();
            let words = ((blen + 8) / 8).max(1);
            if blen == 0 {
                ir.push_str(&format!(
                    "@{} = private unnamed_addr constant {{ i64, i64, i64, i64, i64, [1 x i8] }} {{ i64 -1, i64 5, i64 0, i64 1, i64 0, [1 x i8] zeroinitializer }}, align 8\n",
                    gname
                ));
            } else {
                let escaped = escape_llvm_bytes(text.as_bytes());
                ir.push_str(&format!(
                    "@{} = private unnamed_addr constant {{ i64, i64, i64, i64, i64, [{} x i8] }} {{ i64 -1, i64 5, i64 {}, i64 {}, i64 0, [{} x i8] c\"{}\\00\" }}, align 8\n",
                    gname,
                    blen + 1,
                    blen,
                    words,
                    blen + 1,
                    escaped
                ));
            }
        }
        if !acc.string_globals.is_empty() {
            ir.push('\n');
        }

        for &tag in &acc.unit_enum_tags {
            ir.push_str(&format!(
                "@.unit_enum.{} = private unnamed_addr constant {{ i64, i64, i64, i64, i64, i64 }} {{ i64 -1, i64 {}, i64 0, i64 1, i64 0, i64 0 }}, align 8\n",
                tag, tag
            ));
        }
        if !acc.unit_enum_tags.is_empty() {
            ir.push('\n');
        }

        for (gname, words) in &acc.rcmask_globals {
            let elems: Vec<String> = words.iter().map(|w| format!("i64 {}", *w as i64)).collect();
            ir.push_str(&format!(
                "@{} = private unnamed_addr constant [{} x i64] [{}], align 8\n",
                gname,
                words.len(),
                elems.join(", ")
            ));
        }
        if !acc.rcmask_globals.is_empty() {
            ir.push('\n');
        }

        if uid == root_pkg_id {
            ir.push_str(&root_extra_defs);
        }

        ir.push_str(&acc.fn_defs);
        ir.push_str(TAUT_TBAA_METADATA);

        if debug_info {
            let primary_file_id = dbg_files.first().map(|(id, _, _)| *id).unwrap_or(110);
            ir.push_str("\n!llvm.dbg.cu = !{!100}\n");
            ir.push_str("!llvm.module.flags = !{!101, !102}\n");
            ir.push_str(&format!(
                "!100 = distinct !DICompileUnit(language: DW_LANG_C99, file: !{}, producer: \"Taut LLVM 22 AOT\", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)\n",
                primary_file_id
            ));
            ir.push_str("!101 = !{i32 7, !\"Dwarf Version\", i32 4}\n");
            ir.push_str("!102 = !{i32 2, !\"Debug Info Version\", i32 3}\n");
            ir.push_str("!103 = !DISubroutineType(types: !104)\n");
            ir.push_str("!104 = !{null}\n");
            for (fid, fname, dir) in &dbg_files {
                ir.push_str(&format!(
                    "!{} = !DIFile(filename: \"{}\", directory: \"{}\")\n",
                    fid,
                    fname.replace('\\', "\\\\").replace('"', "\\\""),
                    dir.replace('\\', "\\\\").replace('"', "\\\"")
                ));
            }
            for (sp_id, name, linkage, file_id, line) in &acc.dbg_subprograms {
                ir.push_str(&format!(
                    "!{} = distinct !DISubprogram(name: \"{}\", linkageName: \"{}\", scope: !{}, file: !{}, line: {}, type: !103, scopeLine: {}, spFlags: DISPFlagDefinition, unit: !100)\n",
                    sp_id, name, linkage, file_id, file_id, line, line
                ));
            }
            for (loc_id, line, col, scope_id) in &acc.dbg_locs {
                ir.push_str(&format!(
                    "!{} = !DILocation(line: {}, column: {}, scope: !{})\n",
                    loc_id, line, col, scope_id
                ));
            }
        }
        out_units.push((uid, ir));
    }

    Ok(out_units)
}

pub(super) fn escape_llvm_bytes(bytes: &[u8]) -> String {
    let mut out = String::new();
    for &b in bytes {
        if (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\\' {
            out.push(b as char);
        } else {
            out.push_str(&format!("\\{:02X}", b));
        }
    }
    out
}

