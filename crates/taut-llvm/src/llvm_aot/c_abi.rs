use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CAbiArch {
    Aarch64,
    X86_64SysV,
    X86_64Win64,
}

impl CAbiArch {
    pub(super) fn from_triple(triple: Option<&str>) -> Self {
        if let Some(t) = triple {
            let tl = t.to_ascii_lowercase();
            if tl.contains("aarch64") || tl.contains("arm64") {
                return Self::Aarch64;
            }
            if tl.contains("windows") || tl.contains("msvc") || tl.contains("mingw") {
                return Self::X86_64Win64;
            }
            if tl.contains("x86_64") || tl.contains("amd64") {
                return Self::X86_64SysV;
            }
        }
        if cfg!(target_arch = "aarch64") {
            Self::Aarch64
        } else if cfg!(target_os = "windows") {
            Self::X86_64Win64
        } else {
            Self::X86_64SysV
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum CAbiStructMode {
    /// Passed and returned directly as a single LLVM register value (e.g. `i64`, `[2 x i64]`, `[2 x double]`, `[4 x float]`).
    Direct { llvm_ty: String, slot_bytes: usize },
    /// SysV x86_64 two-eightbyte register pair: passed as 2 scalar params `(eb0, eb1)`, returned as `{ eb0, eb1 }`.
    Pair { eb0: String, eb1: String },
    /// Indirect memory pass: param via `ptr` (or `ptr byval([size x i8]) align <align>` on SysV x86_64);
    /// return via hidden first `ptr sret([size x i8]) align <align>` parameter with `void` return.
    Indirect { size: usize, align: usize, use_byval: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CAbiLeafKind {
    F32,
    F64,
    Int,
}

pub(super) fn collect_c_abi_leaves(
    ty: &TypeExpr,
    base_off: usize,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
    out: &mut Vec<(usize, usize, CAbiLeafKind)>,
) {
    let resolved = resolve_alias_ty(ty, aliases);
    match resolved {
        TypeExpr::Named { name, args, .. } => {
            if let Some(sk) = ScalarKind::from_name(&name) {
                let kind = match sk {
                    ScalarKind::F32 => CAbiLeafKind::F32,
                    ScalarKind::F64 => CAbiLeafKind::F64,
                    _ => CAbiLeafKind::Int,
                };
                out.push((base_off, sk.byte_size(), kind));
            } else if name == "Bool" {
                out.push((base_off, 1, CAbiLeafKind::Int));
            } else if matches!(name.as_str(), "Ptr" | "MutPtr" | "CStr") {
                out.push((base_off, 8, CAbiLeafKind::Int));
            } else if args.is_empty() {
                if let Some(cl) = records.get(&name).and_then(|r| r.c_layout.as_ref()) {
                    for f in &cl.fields {
                        collect_c_abi_leaves(&f.ty, base_off + f.byte_offset, aliases, records, out);
                    }
                } else {
                    out.push((base_off, 8, CAbiLeafKind::Int));
                }
            } else {
                out.push((base_off, 8, CAbiLeafKind::Int));
            }
        }
        TypeExpr::Array { elem, len, .. } => {
            let mut one = Vec::new();
            collect_c_abi_leaves(&elem, 0, aliases, records, &mut one);
            let elem_sz = one
                .iter()
                .map(|(o, s, _)| o + s)
                .max()
                .unwrap_or(8);
            for i in 0..len {
                for &(o, s, k) in &one {
                    out.push((base_off + i * elem_sz + o, s, k));
                }
            }
        }
        _ => out.push((base_off, 8, CAbiLeafKind::Int)),
    }
}

pub(super) fn c_struct_layout_of_ty(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> Option<StructByteLayout> {
    match resolve_alias_ty(ty, aliases) {
        TypeExpr::Named { name, args, .. } if args.is_empty() => {
            records.get(&name).and_then(|r| r.c_layout.clone())
        }
        _ => None,
    }
}

pub(super) fn classify_c_struct_abi(
    arch: CAbiArch,
    lay: &StructByteLayout,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> CAbiStructMode {
    let sz = lay.size.max(1);
    let align = lay.align.max(1);
    let mut leaves = Vec::new();
    for f in &lay.fields {
        collect_c_abi_leaves(&f.ty, f.byte_offset, aliases, records, &mut leaves);
    }
    match arch {
        CAbiArch::Aarch64 => {
            if !lay.is_packed && !lay.is_union && !leaves.is_empty() && leaves.len() <= 4 {
                if leaves.iter().all(|&(_, _, k)| k == CAbiLeafKind::F32) && sz == leaves.len() * 4 {
                    let ty = if leaves.len() == 1 {
                        "float".to_string()
                    } else {
                        format!("[{} x float]", leaves.len())
                    };
                    return CAbiStructMode::Direct { llvm_ty: ty, slot_bytes: sz };
                }
                if leaves.iter().all(|&(_, _, k)| k == CAbiLeafKind::F64) && sz == leaves.len() * 8 {
                    let ty = if leaves.len() == 1 {
                        "double".to_string()
                    } else {
                        format!("[{} x double]", leaves.len())
                    };
                    return CAbiStructMode::Direct { llvm_ty: ty, slot_bytes: sz };
                }
            }
            if sz <= 1 {
                CAbiStructMode::Direct { llvm_ty: "i8".into(), slot_bytes: 1 }
            } else if sz <= 2 {
                CAbiStructMode::Direct { llvm_ty: "i16".into(), slot_bytes: 2 }
            } else if sz <= 4 {
                CAbiStructMode::Direct { llvm_ty: "i32".into(), slot_bytes: 4 }
            } else if sz <= 8 {
                CAbiStructMode::Direct { llvm_ty: "i64".into(), slot_bytes: 8 }
            } else if sz <= 16 {
                CAbiStructMode::Direct { llvm_ty: "[2 x i64]".into(), slot_bytes: 16 }
            } else {
                CAbiStructMode::Indirect { size: sz, align, use_byval: false }
            }
        }
        CAbiArch::X86_64SysV => {
            if sz > 16 || lay.is_packed {
                return CAbiStructMode::Indirect { size: sz, align, use_byval: true };
            }
            let classify_eb = |eb_idx: usize| -> String {
                let start = eb_idx * 8;
                let end = sz.min(start + 8);
                let mut any_int = false;
                let mut f32_cnt = 0usize;
                let mut f64_cnt = 0usize;
                let mut max_end = start;
                for &(off, lsz, kind) in &leaves {
                    let lend = off + lsz;
                    if lend > start && off < end {
                        if lend.min(end) > max_end {
                            max_end = lend.min(end);
                        }
                        match kind {
                            CAbiLeafKind::Int => any_int = true,
                            CAbiLeafKind::F32 => f32_cnt += 1,
                            CAbiLeafKind::F64 => f64_cnt += 1,
                        }
                    }
                }
                if !any_int && (f32_cnt > 0 || f64_cnt > 0) {
                    if f64_cnt > 0 {
                        "double".to_string()
                    } else if f32_cnt >= 2 {
                        "<2 x float>".to_string()
                    } else {
                        "float".to_string()
                    }
                } else {
                    let span = (max_end.saturating_sub(start)).max(1);
                    if span <= 1 {
                        "i8".to_string()
                    } else if span <= 2 {
                        "i16".to_string()
                    } else if span <= 4 {
                        "i32".to_string()
                    } else {
                        "i64".to_string()
                    }
                }
            };
            let eb0 = classify_eb(0);
            if sz <= 8 {
                CAbiStructMode::Direct { llvm_ty: eb0, slot_bytes: 8 }
            } else {
                let eb1 = classify_eb(1);
                CAbiStructMode::Pair { eb0, eb1 }
            }
        }
        CAbiArch::X86_64Win64 => match sz {
            1 => CAbiStructMode::Direct { llvm_ty: "i8".into(), slot_bytes: 1 },
            2 => CAbiStructMode::Direct { llvm_ty: "i16".into(), slot_bytes: 2 },
            4 => CAbiStructMode::Direct { llvm_ty: "i32".into(), slot_bytes: 4 },
            8 => CAbiStructMode::Direct { llvm_ty: "i64".into(), slot_bytes: 8 },
            _ => CAbiStructMode::Indirect { size: sz, align, use_byval: false },
        },
    }
}

pub(super) fn llvm_c_abi_type(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> &'static str {
    match resolve_alias_ty(ty, aliases) {
        TypeExpr::Named { name, .. } => match ScalarKind::from_name(&name) {
            Some(ScalarKind::I8 | ScalarKind::U8) => "i8",
            Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => "i16",
            Some(ScalarKind::I32 | ScalarKind::U32) => "i32",
            Some(ScalarKind::I64 | ScalarKind::U64) => "i64",
            Some(ScalarKind::F32) => "float",
            Some(ScalarKind::F64) => "double",
            None => match name.as_str() {
                "Bool" => "i1",
                "CVoid" => "void",
                "Ptr" | "MutPtr" | "CStr" => "ptr",
                _ => "i64",
            },
        },
        _ => "i64",
    }
}

pub(super) fn llvm_c_decl_sig(
    params: &[ParamDecl],
    ret_ty: Option<&TypeExpr>,
    is_variadic: bool,
    arch: CAbiArch,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> (String, Vec<String>) {
    let mut ptypes: Vec<String> = Vec::new();
    let ret_llvm = if let Some(rt) = ret_ty {
        if let Some(lay) = c_struct_layout_of_ty(rt, aliases, records) {
            match classify_c_struct_abi(arch, &lay, aliases, records) {
                CAbiStructMode::Direct { llvm_ty, .. } => llvm_ty,
                CAbiStructMode::Pair { eb0, eb1 } => format!("{{ {}, {} }}", eb0, eb1),
                CAbiStructMode::Indirect { size, align, .. } => {
                    ptypes.push(format!("ptr sret([{} x i8]) align {}", size, align));
                    "void".to_string()
                }
            }
        } else {
            llvm_c_abi_type(rt, aliases).to_string()
        }
    } else {
        "void".to_string()
    };
    for p in params {
        if let Some(lay) = c_struct_layout_of_ty(&p.ty, aliases, records) {
            match classify_c_struct_abi(arch, &lay, aliases, records) {
                CAbiStructMode::Direct { llvm_ty, .. } => ptypes.push(llvm_ty),
                CAbiStructMode::Pair { eb0, eb1 } => {
                    ptypes.push(eb0);
                    ptypes.push(eb1);
                }
                CAbiStructMode::Indirect { size, align, use_byval } => {
                    if use_byval {
                        ptypes.push(format!("ptr byval([{} x i8]) align {}", size, align));
                    } else {
                        ptypes.push("ptr".to_string());
                    }
                }
            }
        } else {
            ptypes.push(llvm_c_abi_type(&p.ty, aliases).to_string());
        }
    }
    if is_variadic {
        ptypes.push("...".to_string());
    }
    (ret_llvm, ptypes)
}

pub(super) fn emit_c_abi_wrapper(
    f: &FnDecl,
    cname: &str,
    linkage: &str,
    arch: CAbiArch,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
    has_drops: bool,
) -> String {
    let mut sig_params = Vec::new();
    let mut conv_lines = String::new();
    let mut call_args = Vec::new();
    let mut temp_objs: Vec<String> = Vec::new();

    if has_drops {
        conv_lines.push_str("  call void @__taut_init_drops()\n");
    }

    let ret_struct = f
        .ret_ty
        .as_ref()
        .and_then(|rt| c_struct_layout_of_ty(rt, aliases, records))
        .map(|lay| {
            let mode = classify_c_struct_abi(arch, &lay, aliases, records);
            (lay, mode)
        });

    let (ret_llvm, has_sret) = match &ret_struct {
        Some((_, CAbiStructMode::Direct { llvm_ty, .. })) => (llvm_ty.clone(), false),
        Some((_, CAbiStructMode::Pair { eb0, eb1 })) => (format!("{{ {}, {} }}", eb0, eb1), false),
        Some((_, CAbiStructMode::Indirect { size, align, .. })) => {
            sig_params.push(format!("ptr sret([{} x i8]) align {} %c_sret", size, align));
            ("void".to_string(), true)
        }
        None => (
            match &f.ret_ty {
                Some(rt) => llvm_c_abi_type(rt, aliases).to_string(),
                None => "void".to_string(),
            },
            false,
        ),
    };

    for (i, p) in f.params.iter().enumerate() {
        if let Some(lay) = c_struct_layout_of_ty(&p.ty, aliases, records) {
            let mode = classify_c_struct_abi(arch, &lay, aliases, records);
            let obj = format!("%tn_obj_{}", i);
            let dp_i = format!("%tn_dpi_{}", i);
            let dp = format!("%tn_dp_{}", i);
            conv_lines.push_str(&format!(
                "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n",
                obj, lay.size, dp_i, obj, dp, dp_i
            ));
            match mode {
                CAbiStructMode::Direct { llvm_ty, slot_bytes } => {
                    let arg = format!("%c_arg_{}", i);
                    sig_params.push(format!("{} {}", llvm_ty, arg));
                    let tmp = format!("%c_tmp_{}", i);
                    let alloc_sz = slot_bytes.max(lay.size).max(8);
                    conv_lines.push_str(&format!(
                        "  {} = alloca [{} x i8], align {}\n  store {} {}, ptr {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        tmp, alloc_sz, lay.align.max(8), llvm_ty, arg, tmp, dp, tmp, lay.size
                    ));
                }
                CAbiStructMode::Pair { eb0, eb1 } => {
                    let a0 = format!("%c_arg_{}_0", i);
                    let a1 = format!("%c_arg_{}_1", i);
                    sig_params.push(format!("{} {}", eb0, a0));
                    sig_params.push(format!("{} {}", eb1, a1));
                    let tmp = format!("%c_tmp_{}", i);
                    let p1 = format!("%c_tmp1_{}", i);
                    conv_lines.push_str(&format!(
                        "  {} = alloca [16 x i8], align 8\n  store {} {}, ptr {}\n  {} = getelementptr i8, ptr {}, i64 8\n  store {} {}, ptr {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        tmp, eb0, a0, tmp, p1, tmp, eb1, a1, p1, dp, tmp, lay.size
                    ));
                }
                CAbiStructMode::Indirect { size, align, use_byval } => {
                    let arg = format!("%c_arg_{}", i);
                    if use_byval {
                        sig_params.push(format!("ptr byval([{} x i8]) align {} {}", size, align, arg));
                    } else {
                        sig_params.push(format!("ptr {}", arg));
                    }
                    conv_lines.push_str(&format!(
                        "  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        dp, arg, lay.size
                    ));
                }
            }
            call_args.push(format!("i64 {}", obj));
            temp_objs.push(obj);
            continue;
        }
        let cty = llvm_c_abi_type(&p.ty, aliases);
        let arg = format!("%c_arg_{}", i);
        sig_params.push(format!("{} {}", cty, arg));
        let sk = scalar_kind_of_ty(&p.ty, aliases);
        let tn_val = format!("%tn_arg_{}", i);
        match cty {
            "i8" | "i16" | "i32" => {
                let ext = if sk.is_some_and(|k| k.is_unsigned()) { "zext" } else { "sext" };
                conv_lines.push_str(&format!("  {} = {} {} {} to i64\n", tn_val, ext, cty, arg));
            }
            "i1" => {
                conv_lines.push_str(&format!("  {} = zext i1 {} to i64\n", tn_val, arg));
            }
            "float" => {
                let b32 = format!("%fb32_{}", i);
                conv_lines.push_str(&format!(
                    "  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    b32, arg, tn_val, b32
                ));
            }
            "double" => {
                conv_lines.push_str(&format!("  {} = bitcast double {} to i64\n", tn_val, arg));
            }
            "ptr" => {
                conv_lines.push_str(&format!("  {} = ptrtoint ptr {} to i64\n", tn_val, arg));
            }
            _ => {
                call_args.push(format!("i64 {}", arg));
                continue;
            }
        }
        call_args.push(format!("i64 {}", tn_val));
    }

    let mut body = conv_lines;
    body.push_str(&format!(
        "  %raw_ret = call i64 @taut_fn_{}({})\n",
        sanitize(&f.name),
        call_args.join(", ")
    ));
    for t in &temp_objs {
        body.push_str(&format!("  call void @__tn_rc_dec(i64 {})\n", t));
    }

    if let Some((lay, mode)) = ret_struct {
        body.push_str(
            "  %ret_dpi = call i64 @taut_cstruct_data_ptr(i64 %raw_ret)\n  %ret_dp = inttoptr i64 %ret_dpi to ptr\n",
        );
        match mode {
            CAbiStructMode::Direct { llvm_ty, slot_bytes } => {
                let alloc_sz = slot_bytes.max(lay.size).max(8);
                body.push_str(&format!(
                    "  %ret_tmp = alloca [{} x i8], align {}\n  store [{} x i8] zeroinitializer, ptr %ret_tmp\n  call void @llvm.memcpy.p0.p0.i64(ptr %ret_tmp, ptr %ret_dp, i64 {}, i1 false)\n  %out = load {}, ptr %ret_tmp\n  call void @__tn_rc_dec(i64 %raw_ret)\n  ret {} %out\n",
                    alloc_sz, lay.align.max(8), alloc_sz, lay.size, llvm_ty, llvm_ty
                ));
            }
            CAbiStructMode::Pair { eb0, eb1 } => {
                body.push_str(&format!(
                    "  %ret_tmp = alloca [16 x i8], align 8\n  store [16 x i8] zeroinitializer, ptr %ret_tmp\n  call void @llvm.memcpy.p0.p0.i64(ptr %ret_tmp, ptr %ret_dp, i64 {}, i1 false)\n  %r0 = load {}, ptr %ret_tmp\n  %ret_p1 = getelementptr i8, ptr %ret_tmp, i64 8\n  %r1 = load {}, ptr %ret_p1\n  %agg0 = insertvalue {{ {}, {} }} undef, {} %r0, 0\n  %agg1 = insertvalue {{ {}, {} }} %agg0, {} %r1, 1\n  call void @__tn_rc_dec(i64 %raw_ret)\n  ret {{ {}, {} }} %agg1\n",
                    lay.size, eb0, eb1, eb0, eb1, eb0, eb0, eb1, eb1, eb0, eb1
                ));
            }
            CAbiStructMode::Indirect { .. } => {
                let _ = has_sret;
                body.push_str(&format!(
                    "  call void @llvm.memcpy.p0.p0.i64(ptr %c_sret, ptr %ret_dp, i64 {}, i1 false)\n  call void @__tn_rc_dec(i64 %raw_ret)\n  ret void\n",
                    lay.size
                ));
            }
        }
    } else {
        match ret_llvm.as_str() {
            "void" => body.push_str("  ret void\n"),
            "i8" | "i16" | "i32" => {
                body.push_str(&format!(
                    "  %out = trunc i64 %raw_ret to {}\n  ret {} %out\n",
                    ret_llvm, ret_llvm
                ));
            }
            "i1" => {
                body.push_str("  %out = icmp ne i64 %raw_ret, 0\n  ret i1 %out\n");
            }
            "float" => {
                body.push_str(
                    "  %r32 = trunc i64 %raw_ret to i32\n  %out = bitcast i32 %r32 to float\n  ret float %out\n",
                );
            }
            "double" => {
                body.push_str("  %out = bitcast i64 %raw_ret to double\n  ret double %out\n");
            }
            "ptr" => {
                body.push_str("  %out = inttoptr i64 %raw_ret to ptr\n  ret ptr %out\n");
            }
            _ => {
                body.push_str("  ret i64 %raw_ret\n");
            }
        }
    }
    format!(
        "define {}{} @{}({}) {{\nentry:\n{}}}\n",
        linkage,
        ret_llvm,
        cname,
        sig_params.join(", "),
        body
    )
}

