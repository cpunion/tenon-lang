use super::*;

pub fn compile_with_options(
    program: &Program,
    output_path: &Path,
    opts: &BuildOptions,
) -> Result<BuildArtifact, String> {
    if let Some(hpath) = &opts.emit_header_path {
        if let Some(parent) = hpath.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let header = emit_c_header(program);
        fs::write(hpath, header).map_err(|e| e.to_string())?;
    }

    let pid = std::process::id();
    let seq = AOT_TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let tmp_ll = std::env::temp_dir().join(format!("taut_aot_{}_{}.ll", pid, seq));
    let tmp_rt = std::env::temp_dir().join(format!("taut_rt_{}_{}.c", pid, seq));

    let is_freestanding = opts
        .resolved_target
        .as_ref()
        .is_some_and(|t| t.freestanding);
    let is_host_target = opts
        .resolved_target
        .as_ref()
        .map(|t| t.is_host())
        .unwrap_or_else(|| opts.target_triple.is_none());
    let emit_obj_only_early = output_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e == "o" || e == "obj");
    let split_by_package = opts.output_kind == OutputKind::Executable
        && is_host_target
        && !is_freestanding
        && !emit_obj_only_early
        && opts.emit_ll_path.is_none()
        && opts.pgo_gen.is_none()
        && opts.pgo_use.is_none();

    let fast_opt_flag = if opts.optimize_size {
        "-Oz"
    } else {
        match opts.opt_level.as_str() {
            "O0" | "-O0" => "-O0",
            "O1" | "-O1" => "-O1",
            "O2" | "-O2" => "-O2",
            "Os" | "-Os" => "-Os",
            "Oz" | "-Oz" => "-Oz",
            _ => "-O3",
        }
    };

    // Logical program & package bucket slugs so per-package version LRU can evict
    // superseded edits of the same package without touching unchanged stable packages!
    let prog_primary = program
        .source_files
        .first()
        .map(|s| s.as_str())
        .unwrap_or("anon");
    let prog_stem = Path::new(prog_primary)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("app");
    let prog_bucket = taut_syntax::cache::bucket_slug(prog_stem, prog_primary);
    let fast_opt_tag = fast_opt_flag.trim_start_matches('-').to_ascii_lowercase();

    // Whole-build fast-path cache: when program AST, MIR hints, build flags & companion C sources
    // are 100% unchanged, skip `lower_interfaces`, LLVM IR emission, `clang -c`, and linking!
    let fast_bin_paths: Option<(PathBuf, PathBuf)> = if split_by_package {
        resolve_build_cache_dir(opts).map(|cd| {
            let _ = fs::create_dir_all(&cd);
            let fkey = compute_fast_whole_build_key(program, opts, fast_opt_flag);
            let stem = format!("fastbin_v1_{}_{}__{}", prog_bucket, fast_opt_tag, &fkey[..24]);
            (cd.join(format!("{}.out", stem)), cd.join(format!("{}.meta", stem)))
        })
    } else {
        None
    };
    if let Some((ref fbin, ref fmeta)) = fast_bin_paths
        && fbin.is_file()
        && fmeta.is_file()
    {
        if let Ok(meta_txt) = fs::read_to_string(fmeta) {
            let mut parts = meta_txt.split_whitespace();
            if let (Some(ir_s), Some(units_s)) = (parts.next(), parts.next())
                && let (Ok(ir_bytes), Ok(total_units)) =
                    (ir_s.parse::<usize>(), units_s.parse::<usize>())
            {
                taut_syntax::cache::touch_if_stale(fbin);
                taut_syntax::cache::touch_if_stale(fmeta);
                if let Some(parent) = output_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                // Unlink destination first so macOS ARM64 AMFI assigns a fresh Mach-O inode
                // instead of invalidating the cached code signature via in-place O_TRUNC!
                let _ = fs::remove_file(output_path);
                fs::copy(fbin, output_path).map_err(|e| e.to_string())?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(output_path, fs::Permissions::from_mode(0o755));
                }
                let binary_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
                return Ok(BuildArtifact {
                    output_path: output_path.display().to_string(),
                    llvm_ir_bytes: ir_bytes,
                    binary_bytes,
                    opt_level: fast_opt_flag.to_string(),
                    cached_objects: total_units.max(1),
                    compiled_objects: 0,
                });
            }
        }
    }

    let ir_units = emit_llvm_ir_units_with_build_options(program, opts, split_by_package)?;
    let total_ir_bytes: usize = ir_units.iter().map(|(_, u)| u.len()).sum();
    let ir = if ir_units.len() == 1 {
        ir_units[0].1.clone()
    } else {
        String::new()
    };
    if ir_units.len() == 1 {
        fs::write(&tmp_ll, &ir).map_err(|e| e.to_string())?;
    }
    let uses_os = ir_units.iter().any(|(_, u)| ir_uses_os_syscalls(u));
    let uses_http = ir_units.iter().any(|(_, u)| ir_uses_http_syscalls(u));
    let uses_sync = ir_units.iter().any(|(_, u)| ir_uses_sync_runtime(u));
    let uses_net = ir_units.iter().any(|(_, u)| ir_uses_net_runtime(u));
    let uses_sys_core = ir_units.iter().any(|(_, u)| ir_uses_systems_core(u));

    let target_clang_args: Vec<String> = if let Some(rt) = &opts.resolved_target {
        rt.clang_compile_args()
    } else if let Some(triple) = &opts.target_triple {
        vec![format!("--target={}", triple)]
    } else {
        Vec::new()
    };

    let aot_rt = taut_aot_runtime_c();
    let mut rt_c = String::with_capacity(aot_rt.len() + 16384);
    if is_freestanding {
        rt_c.push_str(TAUT_AOT_FREESTANDING_RT_C);
    } else {
        if opts.optimize_size && !opts.debug_info {
            rt_c.push_str("#define TAUT_RT_MINIMAL_SIZE 1\n");
        }
        let is_lib_export = matches!(opts.output_kind, OutputKind::StaticLib | OutputKind::SharedLib);
        if uses_sync {
            rt_c.push_str("#define TAUT_THREAD_SAFE 1\n#define TAUT_USE_SYNC 1\n");
        } else if is_lib_export {
            rt_c.push_str("#define TAUT_THREAD_SAFE 1\n");
        }
        rt_c.push_str(aot_rt);
        if uses_sys_core {
            rt_c.push_str(TAUT_AOT_SYSTEMS_CORE_C);
        }
        if uses_sync {
            rt_c.push_str(TAUT_AOT_SYNC_C);
        }
        if uses_net {
            rt_c.push_str(TAUT_AOT_NET_C);
        }
        if uses_os {
            rt_c.push_str(TAUT_AOT_OS_C);
        }
        if uses_http {
            rt_c.push_str(TAUT_AOT_HTTP_C);
        }
        if opts.output_kind == OutputKind::Executable {
            if uses_os {
                rt_c.push_str(TAUT_AOT_MAIN_CLI_C);
            } else {
                rt_c.push_str(TAUT_AOT_MAIN_STATS_C);
            }
        }
    }
    fs::write(&tmp_rt, &rt_c).map_err(|e| e.to_string())?;

    if let Some(p) = &opts.emit_ll_path {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(p, &ir).map_err(|e| e.to_string())?;
    }
    if let Some(parent) = output_path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let opt_flag = if opts.optimize_size {
        "-Oz"
    } else {
        match opts.opt_level.as_str() {
            "O0" | "-O0" => "-O0",
            "O1" | "-O1" => "-O1",
            "O2" | "-O2" => "-O2",
            "Os" | "-Os" => "-Os",
            "Oz" | "-Oz" => "-Oz",
            _ => "-O3",
        }
    };
    let use_gc_sections = !is_freestanding
        && (opts.optimize_size || (!opts.debug_info && opt_flag != "-O0"));
    let do_strip = opts.strip_symbols || (opts.optimize_size && !opts.debug_info);

    let apple_target = opts.resolved_target.as_ref().map(|t| t.is_apple()).unwrap_or_else(||
        opts.target_triple.as_deref().map_or(cfg!(target_vendor = "apple"), |t| t.contains("-apple-")));
    let windows_target = opts.resolved_target.as_ref().map(|t| t.is_windows()).unwrap_or_else(||
        opts.target_triple.as_deref().map_or(cfg!(target_os = "windows"), |t| t.contains("windows")));
    let target_os_tag = if apple_target {
        "macos"
    } else if windows_target {
        "windows"
    } else {
        "linux"
    };

    // Collect `@ffi.link("lib")`, `@ffi.link(framework = "Metal")`, and `@ffi.c_src("companion.m")` attributes
    let mut all_link_libs: Vec<String> = Vec::new();
    let mut all_link_frameworks: Vec<String> = Vec::new();
    let mut all_c_sources: Vec<PathBuf> = Vec::new();
    for item in &program.items {
        let (attrs_opt, span_fid) = match item {
            Item::ExternFn(ef) => (Some(&ef.attrs), ef.span.file_id),
            Item::Fn(f) => (Some(&f.attrs), f.span.file_id),
            _ => (None, 0),
        };
        if let Some(attrs) = attrs_opt {
            for lib in taut_syntax::layout::extract_link_libs_for_os(attrs, target_os_tag) {
                if !all_link_libs.contains(&lib) {
                    all_link_libs.push(lib);
                }
            }
            for fw in taut_syntax::layout::extract_link_frameworks_for_os(attrs, target_os_tag) {
                if !all_link_frameworks.contains(&fw) {
                    all_link_frameworks.push(fw);
                }
            }
            let src_dir = program
                .source_files
                .get(span_fid as usize)
                .and_then(|sf| Path::new(sf).parent().map(|p| p.to_path_buf()));
            for rel in taut_syntax::layout::extract_c_sources_for_os(attrs, target_os_tag) {
                let candidate = if let Some(dir) = &src_dir {
                    let p = dir.join(&rel);
                    if p.exists() { p } else { PathBuf::from(&rel) }
                } else {
                    PathBuf::from(&rel)
                };
                let canon = fs::canonicalize(&candidate).unwrap_or(candidate);
                if !all_c_sources.contains(&canon) {
                    all_c_sources.push(canon);
                }
            }
        }
    }
    for lib in &opts.link_libs {
        if !all_link_libs.contains(lib) {
            all_link_libs.push(lib.clone());
        }
    }
    for csrc in &opts.extra_c_sources {
        let canon = fs::canonicalize(csrc).unwrap_or_else(|_| csrc.clone());
        if !all_c_sources.contains(&canon) {
            all_c_sources.push(canon);
        }
    }

    let has_objc_sources = all_c_sources.iter().any(|p| {
        p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e == "m" || e == "mm")
    });

    let has_thin_lto_linker = cfg!(target_os = "macos")
        || Command::new("ld.lld")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
    let use_thin_lto = opts.output_kind == OutputKind::Executable
        && (opt_flag == "-O3" || opts.optimize_size)
        && !opts.debug_info
        && opts.target_triple.is_none()
        && !has_objc_sources
        && has_thin_lto_linker;

    // Content-addressed SHA-256 incremental object cache (respects TAUT_NO_CACHE=1 / TAUT_NO_DISK_CACHE=1)
    let cache_dir = resolve_build_cache_dir(opts);
    if let Some(cd) = &cache_dir {
        let _ = fs::create_dir_all(cd);
    }
    let flags_sig = format!(
        "opt={}|dbg={}|lto={}|gc={}|triple={}|args={}|sysroot={}",
        opt_flag,
        opts.debug_info,
        use_thin_lto,
        use_gc_sections,
        opts.target_triple.as_deref().unwrap_or("host"),
        target_clang_args.join(" "),
        opts.sysroot
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default()
    );

    let rt_feat_mask: u8 = ((is_freestanding as u8) << 0)
        | (((opts.optimize_size && !opts.debug_info) as u8) << 1)
        | ((uses_sys_core as u8) << 2)
        | ((uses_sync as u8) << 3)
        | ((uses_net as u8) << 4)
        | ((uses_os as u8) << 5)
        | ((uses_http as u8) << 6);

    let flags_tag = taut_syntax::cache::short_stable_tag(&flags_sig);

    let mut cached_objects = 0usize;
    let mut compiled_objects = 0usize;
    let mut temp_objs_to_clean: Vec<PathBuf> = Vec::new();

    let rt_input_path = if opts.output_kind == OutputKind::Executable && is_host_target {
        if let Some(cd) = &cache_dir {
            let rt_key = sha256_hex_parts(&[b"rt-v1", rt_c.as_bytes(), flags_sig.as_bytes()]);
            let rt_cache_obj = cd.join(format!(
                "rt_f{:02x}_{}__{}.o",
                rt_feat_mask,
                flags_tag,
                &rt_key[..24]
            ));
            if rt_cache_obj.is_file() {
                taut_syntax::cache::touch_if_stale(&rt_cache_obj);
                cached_objects += 1;
                rt_cache_obj
            } else {
                let rt_tmp_obj = cd.join(format!("rt_tmp_{}_{}.o", pid, seq));
                let mut crt = Command::new("clang");
                crt.arg(opt_flag).arg("-c");
                if use_gc_sections {
                    crt.args(["-ffunction-sections", "-fdata-sections"]);
                }
                if use_thin_lto {
                    crt.arg("-flto=thin");
                }
                for ta in &target_clang_args {
                    crt.arg(ta);
                }
                if let Some(sr) = &opts.sysroot {
                    crt.arg("--sysroot").arg(sr);
                }
                if opts.debug_info {
                    crt.arg("-g");
                }
                crt.args([tmp_rt.to_str().unwrap(), "-o", rt_tmp_obj.to_str().unwrap()]);
                if crt.output().is_ok_and(|o| o.status.success()) {
                    compiled_objects += 1;
                    let _ = fs::rename(&rt_tmp_obj, &rt_cache_obj);
                }
                if rt_cache_obj.is_file() {
                    rt_cache_obj
                } else {
                    tmp_rt.clone()
                }
            }
        } else {
            compiled_objects += 1;
            tmp_rt.clone()
        }
    } else {
        compiled_objects += 1;
        tmp_rt.clone()
    };

    let res = match opts.output_kind {
        OutputKind::Object => {
            let mut c1 = Command::new("clang");
            c1.arg(opt_flag).arg("-c").arg("-Wno-override-module");
            if !windows_target && !is_freestanding {
                c1.arg("-fPIC");
            }
            for ta in &target_clang_args {
                c1.arg(ta);
            }
            if let Some(sr) = &opts.sysroot {
                c1.arg("--sysroot").arg(sr);
            }
            if opts.debug_info {
                c1.arg("-g");
            }
            c1.args([tmp_ll.to_str().unwrap(), "-o", output_path.to_str().unwrap()]);
            let o1 = c1.output().map_err(|e| format!("clang failed: {}", e))?;
            if !o1.status.success() {
                Err(format!(
                    "LLVM clang -c (target object) failed:\n{}",
                    String::from_utf8_lossy(&o1.stderr)
                ))
            } else {
                Ok(())
            }
        }
        OutputKind::StaticLib => {
            let tmp_obj_ll = std::env::temp_dir().join(format!("taut_ll_{}_{}.o", pid, seq));
            let tmp_obj_rt = std::env::temp_dir().join(format!("taut_rt_{}_{}.o", pid, seq));
            let mut extra_objs: Vec<PathBuf> = Vec::new();

            let mut c1 = Command::new("clang");
            c1.arg(opt_flag).arg("-c").arg("-Wno-override-module");
            if !windows_target && !is_freestanding {
                c1.arg("-fPIC");
            }
            for ta in &target_clang_args {
                c1.arg(ta);
            }
            if let Some(sr) = &opts.sysroot {
                c1.arg("--sysroot").arg(sr);
            }
            if opts.debug_info {
                c1.arg("-g");
            }
            c1.args([tmp_ll.to_str().unwrap(), "-o", tmp_obj_ll.to_str().unwrap()]);
            let o1 = c1.output().map_err(|e| format!("clang failed: {}", e))?;
            if !o1.status.success() {
                let _ = fs::remove_file(&tmp_ll);
                let _ = fs::remove_file(&tmp_rt);
                return Err(format!(
                    "LLVM clang -c (IR) failed:\n{}",
                    String::from_utf8_lossy(&o1.stderr)
                ));
            }

            let compile_rt = is_host_target || is_freestanding || opts.sysroot.is_some();
            if compile_rt {
                let mut c2 = Command::new("clang");
                c2.arg(opt_flag).arg("-c");
                if !windows_target && !is_freestanding {
                    c2.arg("-fPIC");
                }
                for ta in &target_clang_args {
                    c2.arg(ta);
                }
                if let Some(sr) = &opts.sysroot {
                    c2.arg("--sysroot").arg(sr);
                }
                if opts.debug_info {
                    c2.arg("-g");
                }
                c2.args([tmp_rt.to_str().unwrap(), "-o", tmp_obj_rt.to_str().unwrap()]);
                let o2 = c2.output().map_err(|e| format!("clang failed: {}", e))?;
                if !o2.status.success() {
                    let _ = fs::remove_file(&tmp_ll);
                    let _ = fs::remove_file(&tmp_rt);
                    let _ = fs::remove_file(&tmp_obj_ll);
                    return Err(format!(
                        "LLVM clang -c (RT) failed:\n{}",
                        String::from_utf8_lossy(&o2.stderr)
                    ));
                }
            }

            for (idx, csrc) in all_c_sources.iter().enumerate() {
                let eo = std::env::temp_dir().join(format!("taut_ex_{}_{}_{}.o", pid, seq, idx));
                let mut ce = Command::new("clang");
                ce.arg(opt_flag).arg("-c");
                if !windows_target && !is_freestanding {
                    ce.arg("-fPIC");
                }
                for ta in &target_clang_args {
                    ce.arg(ta);
                }
                if let Some(sr) = &opts.sysroot {
                    ce.arg("--sysroot").arg(sr);
                }
                if apple_target && csrc.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "m" || e == "mm") {
                    ce.arg("-fobjc-arc");
                }
                if opts.debug_info {
                    ce.arg("-g");
                }
                ce.args([csrc.to_str().unwrap(), "-o", eo.to_str().unwrap()]);
                let oe = ce.output().map_err(|e| format!("clang failed: {}", e))?;
                if !oe.status.success() {
                    return Err(format!(
                        "LLVM clang -c ({}) failed:\n{}",
                        csrc.display(),
                        String::from_utf8_lossy(&oe.stderr)
                    ));
                }
                extra_objs.push(eo);
            }

            let _ = fs::remove_file(output_path);
            let ar_tool = if !is_host_target {
                if Command::new("llvm-ar").arg("--version").output().is_ok_and(|o| o.status.success()) {
                    "llvm-ar"
                } else if Path::new("/opt/homebrew/opt/llvm/bin/llvm-ar").exists() {
                    "/opt/homebrew/opt/llvm/bin/llvm-ar"
                } else {
                    "ar"
                }
            } else {
                "ar"
            };
            let mut ar = Command::new(ar_tool);
            ar.args(["rcs", output_path.to_str().unwrap(), tmp_obj_ll.to_str().unwrap()]);
            if compile_rt {
                ar.arg(tmp_obj_rt.to_str().unwrap());
            }
            for eo in &extra_objs {
                ar.arg(eo.to_str().unwrap());
            }
            let oar = ar.output().map_err(|e| format!("ar rcs failed: {}", e))?;
            let _ = fs::remove_file(&tmp_obj_ll);
            let _ = fs::remove_file(&tmp_obj_rt);
            for eo in &extra_objs {
                let _ = fs::remove_file(eo);
            }
            if !oar.status.success() {
                Err(format!("ar rcs failed:\n{}", String::from_utf8_lossy(&oar.stderr)))
            } else {
                Ok(())
            }
        }
        OutputKind::SharedLib | OutputKind::Executable => {
            let emit_obj_only = output_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e == "o" || e == "obj");
            let is_target_gpu_bundle = opts.resolved_target.as_ref().is_some_and(|t| {
                (t.os == "linux" || t.os == "windows")
                    && t.build_tags
                        .iter()
                        .any(|b| b == "cuda" || b == "rocm" || b == "vulkan")
            });
            let is_target_win_bundle = opts
                .resolved_target
                .as_ref()
                .is_some_and(|t| t.os == "windows");
            let cross_gpu_bundle = opts.output_kind == OutputKind::Executable
                && !emit_obj_only
                && is_target_gpu_bundle
                && !is_host_target
                && opts.sysroot.is_none();
            if cross_gpu_bundle {
                // Cross-compiling a standalone Zero-Rust Linux/Windows GPU (CUDA/ROCm/Vulkan) binary without a target sysroot:
                // emit target-compiled object (`<out>.o`/`.obj`), cross-OS C runtime `<out>_rt.c`, and 1-command link script!
                let out_str = output_path.to_string_lossy().to_string();
                let obj_ext = if is_target_win_bundle { "obj" } else { "o" };
                let obj_path = PathBuf::from(format!("{}.{}", out_str, obj_ext));
                let rt_out_path = PathBuf::from(format!("{}_rt.c", out_str));
                let script_path = PathBuf::from(format!(
                    "{}_link.{}",
                    out_str,
                    if is_target_win_bundle { "bat" } else { "sh" }
                ));
                let mut c1 = Command::new("clang");
                c1.arg(opt_flag).arg("-c").arg("-Wno-override-module");
                for ta in &target_clang_args {
                    c1.arg(ta);
                }
                if opts.debug_info {
                    c1.arg("-g");
                }
                c1.args([tmp_ll.to_str().unwrap(), "-o", obj_path.to_str().unwrap()]);
                let o1 = c1.output().map_err(|e| format!("clang failed: {}", e))?;
                if !o1.status.success() {
                    Err(format!(
                        "LLVM clang -c (cross GPU object) failed:\n{}",
                        String::from_utf8_lossy(&o1.stderr)
                    ))
                } else {
                    fs::write(&rt_out_path, &rt_c).map_err(|e| e.to_string())?;
                    let obj_fname = obj_path.file_name().and_then(|s| s.to_str()).unwrap_or("app.o");
                    let rt_fname = rt_out_path.file_name().and_then(|s| s.to_str()).unwrap_or("app_rt.c");
                    let out_name = output_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("taut_gpu_app");
                    // Bundle all companion `@ffi.c_src` files AND their local `#include "..."` headers
                    // into a self-contained sibling `<out>_src/` directory and emit strictly relative paths
                    // (ZERO host build-machine absolute paths in `_link.bat` / `_link.sh`!).
                    let out_parent = output_path.parent().unwrap_or_else(|| Path::new("."));
                    let bundle_dir_name = format!("{}_src", out_name.trim_end_matches(".exe"));
                    let bundle_dir = out_parent.join(&bundle_dir_name);
                    let bundled_rel_csrcs = bundle_companion_c_sources(&all_c_sources, &bundle_dir)?;
                    let link_cmd = if is_target_win_bundle {
                        let exe_name = format!("{}.exe", out_name.trim_end_matches(".exe"));
                        let mut clang_args = format!(
                            "{} \"%DIR%{}\" \"%DIR%{}\"",
                            opt_flag, obj_fname, rt_fname
                        );
                        let mut msvc_args = format!("\"%DIR%{}\" \"%DIR%{}\"", obj_fname, rt_fname);
                        for rel in &bundled_rel_csrcs {
                            let win_rel = rel.replace('/', "\\");
                            clang_args.push_str(&format!(" \"%DIR%{}\\{}\"", bundle_dir_name, win_rel));
                            msvc_args.push_str(&format!(" \"%DIR%{}\\{}\"", bundle_dir_name, win_rel));
                        }
                        clang_args.push_str(" -lws2_32");
                        msvc_args.push_str(" ws2_32.lib");
                        for lib in &all_link_libs {
                            clang_args.push_str(&format!(" -l{}", lib));
                            msvc_args.push_str(&format!(" {}.lib", lib));
                        }
                        format!(
                            "@echo off\r\nsetlocal\r\nset \"DIR=%~dp0\"\r\nif \"%CC%\"==\"\" (\r\n  where clang >nul 2>nul && (set \"CC=clang\") || (set \"CC=cl\")\r\n)\r\nif /I \"%CC%\"==\"cl\" (\r\n  cl /nologo /O2 /MD {} /Fe:\"%DIR%{}\"\r\n) else (\r\n  \"%CC%\" {} -o \"%DIR%{}\"\r\n)\r\n",
                            msvc_args, exe_name, clang_args, exe_name
                        )
                    } else {
                        let mut s = format!(
                            "#!/usr/bin/env sh\nset -eu\nDIR=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\"\nCC=\"${{CC:-clang}}\"\n\"$CC\" {} -s \"$DIR/{}\" \"$DIR/{}\"",
                            opt_flag, obj_fname, rt_fname
                        );
                        for rel in &bundled_rel_csrcs {
                            s.push_str(&format!(" \"$DIR/{}/{}\"", bundle_dir_name, rel));
                        }
                        s.push_str(" -lm -ldl -lpthread -lrt");
                        for lib in &all_link_libs {
                            s.push_str(&format!(" -l{}", lib));
                        }
                        s.push_str(&format!(" -o \"$DIR/{}\"\n", out_name));
                        s
                    };
                    fs::write(&script_path, &link_cmd).map_err(|e| e.to_string())?;
                    fs::copy(&obj_path, output_path).map_err(|e| e.to_string())?;
                    Ok(())
                }
            } else {
            // Package-level & single-unit content-addressed `.o` incremental compilation
            let mut compiled_ir_inputs: Vec<PathBuf> = Vec::new();
            let mut compiled_c_inputs: Vec<PathBuf> = Vec::new();
            let use_obj_cache = !emit_obj_only
                && opts.output_kind == OutputKind::Executable
                && is_host_target
                && opts.pgo_gen.is_none()
                && opts.pgo_use.is_none()
                && (cache_dir.is_some() || ir_units.len() > 1);

            if use_obj_cache {
                // Precompute stable per-package logical buckets from canonical source file paths
                // so unchanged packages (e.g. stdlib) share one cross-project bucket and survive GC!
                let mut pkg_files: BTreeMap<u32, Vec<String>> = BTreeMap::new();
                for (fid, sf) in program.source_files.iter().enumerate() {
                    let pid_key = program.file_packages.get(fid).copied().unwrap_or(0);
                    pkg_files.entry(pid_key).or_default().push(sf.clone());
                }
                let unit_buckets: Vec<String> = ir_units
                    .iter()
                    .map(|(pkg_id, _)| {
                        if let Some(files) = pkg_files.get(pkg_id) {
                            let mut sorted = files.clone();
                            sorted.sort();
                            let first = sorted.first().map(|s| s.as_str()).unwrap_or("pkg");
                            let stem = Path::new(first)
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("pkg");
                            let canon = sorted.join("|");
                            taut_syntax::cache::bucket_slug(stem, &canon)
                        } else {
                            format!("{}_p{}", prog_bucket, pkg_id)
                        }
                    })
                    .collect();

                // Parallel compilation of uncached IR package units & companion C/ObjC sources!
                let ir_results: Vec<Result<(PathBuf, bool, bool), String>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(ir_units.len());
                    for (u_idx, (pkg_id, unit_ir)) in ir_units.iter().enumerate() {
                        let pkg_id = *pkg_id;
                        let unit_ir = unit_ir.as_str();
                        let unit_bucket = unit_buckets[u_idx].as_str();
                        let flags_sig_ref = flags_sig.as_str();
                        let flags_tag_ref = flags_tag.as_str();
                        let cache_dir_ref = cache_dir.as_ref();
                        let target_args_ref = &target_clang_args;
                        let sysroot_ref = opts.sysroot.as_ref();
                        let debug_info = opts.debug_info;
                        handles.push(s.spawn(move || -> Result<(PathBuf, bool, bool), String> {
                            let ukey = sha256_hex_parts(&[b"ir-v1", unit_ir.as_bytes(), flags_sig_ref.as_bytes()]);
                            if let Some(cd) = cache_dir_ref {
                                // Distinguish distinct monomorphized generic instantiations across repos
                                // so Repo A (`Map[Text, Int]`) and Repo B (`Map[Int, Float]`) get separate
                                // buckets and never evict each other, while identical instantiations share 100%!
                                let sym_tag = unit_def_sym_tag(unit_ir);
                                let cached_o = cd.join(format!(
                                    "unit_{}_{}_{}__{}.o",
                                    unit_bucket,
                                    sym_tag,
                                    flags_tag_ref,
                                    &ukey[..24]
                                ));
                                if cached_o.is_file() {
                                    taut_syntax::cache::touch_if_stale(&cached_o);
                                    return Ok((cached_o, true, false));
                                }
                                let tmp_u_ll = cd.join(format!("unit_tmp_{}_{}_{}.ll", pid, seq, u_idx));
                                let tmp_u_o = cd.join(format!("unit_tmp_{}_{}_{}.o", pid, seq, u_idx));
                                fs::write(&tmp_u_ll, unit_ir).map_err(|e| e.to_string())?;
                                let mut cu = Command::new("clang");
                                cu.arg(opt_flag).arg("-c").arg("-Wno-override-module");
                                if use_gc_sections {
                                    cu.args(["-ffunction-sections", "-fdata-sections"]);
                                }
                                if use_thin_lto {
                                    cu.arg("-flto=thin");
                                }
                                for ta in target_args_ref {
                                    cu.arg(ta);
                                }
                                if let Some(sr) = sysroot_ref {
                                    cu.arg("--sysroot").arg(sr);
                                }
                                if debug_info {
                                    cu.arg("-g");
                                }
                                cu.args([tmp_u_ll.to_str().unwrap(), "-o", tmp_u_o.to_str().unwrap()]);
                                let ou = cu.output().map_err(|e| format!("failed to invoke LLVM clang -c: {}", e))?;
                                let _ = fs::remove_file(&tmp_u_ll);
                                if !ou.status.success() {
                                    let _ = fs::remove_file(&tmp_u_o);
                                    return Err(format!(
                                        "LLVM clang -c (unit pkg={}) failed:\nstdout: {}\nstderr: {}",
                                        pkg_id,
                                        String::from_utf8_lossy(&ou.stdout),
                                        String::from_utf8_lossy(&ou.stderr)
                                    ));
                                }
                                let _ = fs::rename(&tmp_u_o, &cached_o);
                                Ok((cached_o, false, false))
                            } else {
                                let tmp_u_ll = std::env::temp_dir().join(format!("taut_u_{}_{}_{}.ll", pid, seq, u_idx));
                                let tmp_u_o = std::env::temp_dir().join(format!("taut_u_{}_{}_{}.o", pid, seq, u_idx));
                                fs::write(&tmp_u_ll, unit_ir).map_err(|e| e.to_string())?;
                                let mut cu = Command::new("clang");
                                cu.arg(opt_flag).arg("-c").arg("-Wno-override-module");
                                if use_gc_sections {
                                    cu.args(["-ffunction-sections", "-fdata-sections"]);
                                }
                                if use_thin_lto {
                                    cu.arg("-flto=thin");
                                }
                                for ta in target_args_ref {
                                    cu.arg(ta);
                                }
                                if let Some(sr) = sysroot_ref {
                                    cu.arg("--sysroot").arg(sr);
                                }
                                if debug_info {
                                    cu.arg("-g");
                                }
                                cu.args([tmp_u_ll.to_str().unwrap(), "-o", tmp_u_o.to_str().unwrap()]);
                                let ou = cu.output().map_err(|e| format!("failed to invoke LLVM clang -c: {}", e))?;
                                let _ = fs::remove_file(&tmp_u_ll);
                                if !ou.status.success() {
                                    let _ = fs::remove_file(&tmp_u_o);
                                    return Err(format!(
                                        "LLVM clang -c (unit pkg={}) failed:\nstdout: {}\nstderr: {}",
                                        pkg_id,
                                        String::from_utf8_lossy(&ou.stdout),
                                        String::from_utf8_lossy(&ou.stderr)
                                    ));
                                }
                                Ok((tmp_u_o, false, true))
                            }
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("unit compile thread panicked".into()))).collect()
                });
                for item in ir_results {
                    let (obj_p, was_cached, is_tmp) = item?;
                    if was_cached {
                        cached_objects += 1;
                    } else {
                        compiled_objects += 1;
                    }
                    if is_tmp {
                        temp_objs_to_clean.push(obj_p.clone());
                    }
                    compiled_ir_inputs.push(obj_p);
                }

                let c_results: Vec<Result<(PathBuf, bool), String>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(all_c_sources.len());
                    for (c_idx, csrc) in all_c_sources.iter().enumerate() {
                        let flags_sig_ref = flags_sig.as_str();
                        let flags_tag_ref = flags_tag.as_str();
                        let cache_dir_ref = cache_dir.as_ref();
                        let target_args_ref = &target_clang_args;
                        let sysroot_ref = opts.sysroot.as_ref();
                        let debug_info = opts.debug_info;
                        handles.push(s.spawn(move || -> Result<(PathBuf, bool), String> {
                            if let Some(cd) = cache_dir_ref {
                                let mut h = Sha256::new();
                                h.update(b"csrc-v1\x00");
                                h.update(flags_sig_ref.as_bytes());
                                h.update(b"\x00");
                                let mut visited = BTreeSet::new();
                                hash_c_source_tree(csrc, &mut visited, &mut h);
                                let ckey = format!("{:x}", h.finalize());
                                let cstem = csrc
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("csrc");
                                let cbucket = taut_syntax::cache::bucket_slug(
                                    cstem,
                                    &csrc.to_string_lossy(),
                                );
                                let cached_co = cd.join(format!(
                                    "csrc_{}_{}__{}.o",
                                    cbucket,
                                    flags_tag_ref,
                                    &ckey[..24]
                                ));
                                if cached_co.is_file() {
                                    taut_syntax::cache::touch_if_stale(&cached_co);
                                    return Ok((cached_co, true));
                                }
                                let tmp_co = cd.join(format!("csrc_tmp_{}_{}_{}.o", pid, seq, c_idx));
                                let mut cc = Command::new("clang");
                                cc.arg(opt_flag).arg("-c");
                                if use_gc_sections {
                                    cc.args(["-ffunction-sections", "-fdata-sections"]);
                                }
                                for ta in target_args_ref {
                                    cc.arg(ta);
                                }
                                if let Some(sr) = sysroot_ref {
                                    cc.arg("--sysroot").arg(sr);
                                }
                                if apple_target && csrc.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "m" || e == "mm") {
                                    cc.arg("-fobjc-arc");
                                }
                                if debug_info {
                                    cc.arg("-g");
                                }
                                cc.args([csrc.to_str().unwrap(), "-o", tmp_co.to_str().unwrap()]);
                                let oc = cc.output().map_err(|e| format!("clang -c ({}) failed: {}", csrc.display(), e))?;
                                if !oc.status.success() {
                                    let _ = fs::remove_file(&tmp_co);
                                    return Err(format!(
                                        "LLVM clang -c ({}) failed:\n{}",
                                        csrc.display(),
                                        String::from_utf8_lossy(&oc.stderr)
                                    ));
                                }
                                let _ = fs::rename(&tmp_co, &cached_co);
                                Ok((cached_co, false))
                            } else {
                                Ok((csrc.clone(), false))
                            }
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("csrc compile thread panicked".into()))).collect()
                });
                for item in c_results {
                    let (obj_p, was_cached) = item?;
                    if was_cached {
                        cached_objects += 1;
                    } else {
                        compiled_objects += 1;
                    }
                    compiled_c_inputs.push(obj_p);
                }
            } else {
                compiled_objects += 1 + all_c_sources.len();
            }

            let mut cmd = Command::new("clang");
            cmd.arg(opt_flag);
            for ta in &target_clang_args {
                cmd.arg(ta);
            }
            if let Some(sr) = &opts.sysroot {
                cmd.arg("--sysroot").arg(sr);
            }
            if let Some(ld) = &opts.linker {
                cmd.arg(format!("-fuse-ld={}", ld));
            }
            if let Some(pg) = &opts.pgo_gen {
                cmd.arg(format!("-fprofile-instr-generate={}", pg.display()));
            }
            if let Some(pu) = &opts.pgo_use {
                cmd.arg(format!("-fprofile-instr-use={}", pu.display()));
            }
            if opts.debug_info {
                cmd.arg("-g");
            }
            if emit_obj_only {
                cmd.args(["-c", "-Wno-override-module", tmp_ll.to_str().unwrap()]);
            } else {
                if opts.output_kind == OutputKind::SharedLib {
                    cmd.args(["-shared", "-fPIC"]);
                } else if use_thin_lto {
                    cmd.arg("-flto=thin");
                    if cfg!(target_os = "linux") && opts.linker.is_none() {
                        cmd.arg("-fuse-ld=lld");
                    }
                }
                if has_objc_sources && apple_target && !use_obj_cache {
                    cmd.arg("-fobjc-arc");
                }
                if is_target_gpu_bundle && !is_target_win_bundle && opts.output_kind == OutputKind::Executable && !opts.debug_info {
                    cmd.arg("-s");
                }
                if use_gc_sections {
                    if apple_target {
                        cmd.arg("-Wl,-dead_strip");
                    } else {
                        cmd.arg("-Wl,--gc-sections");
                    }
                }
                if do_strip {
                    if apple_target {
                        cmd.args(["-Wl,-x", "-Wl,-S"]);
                    } else {
                        cmd.arg("-Wl,-s");
                    }
                }
                cmd.arg("-Wno-override-module");
                if use_obj_cache {
                    for uo in &compiled_ir_inputs {
                        cmd.arg(uo.to_str().unwrap());
                    }
                    cmd.arg(rt_input_path.to_str().unwrap());
                    for co in &compiled_c_inputs {
                        cmd.arg(co.to_str().unwrap());
                    }
                } else {
                    cmd.args([
                        tmp_ll.to_str().unwrap(),
                        rt_input_path.to_str().unwrap(),
                    ]);
                    for csrc in &all_c_sources {
                        cmd.arg(csrc.to_str().unwrap());
                    }
                }
                for dir in &opts.link_dirs {
                    cmd.arg(format!("-L{}", dir));
                }
                if is_target_win_bundle {
                    cmd.arg("-lws2_32");
                } else {
                    if uses_http {
                        cmd.args(["-lcurl", "-lpthread"]);
                    } else if (uses_sync || matches!(opts.output_kind, OutputKind::StaticLib | OutputKind::SharedLib) || is_target_gpu_bundle) && !is_freestanding {
                        cmd.arg("-lpthread");
                    }
                    if ((cfg!(target_os = "linux") && is_host_target) || is_target_gpu_bundle) && !is_freestanding {
                        cmd.args(["-lm", "-ldl"]);
                    }
                }
                for lib in &all_link_libs {
                    cmd.arg(format!("-l{}", lib));
                }
                if apple_target {
                    for fw in &all_link_frameworks { cmd.args(["-framework", fw]); }
                }
                if let Some(rt) = &opts.resolved_target {
                    for ldf in &rt.ldflags {
                        cmd.arg(format!("-Wl,{}", ldf));
                    }
                }
            }
            // Full linked-binary cache when all inputs are content-addressed `.o` units in `cache_dir`:
            // if nothing changed (same IR unit hashes, runtime obj, C/ObjC shim objs, link flags & libs),
            // skip `clang`/`ld` completely and copy the cached executable in ~1ms!
            let cached_bin_path: Option<PathBuf> = if use_obj_cache {
                cache_dir.as_ref().map(|cd| {
                    let mut parts: Vec<String> = Vec::new();
                    parts.push("bin-v1".into());
                    parts.push(flags_sig.clone());
                    for uo in &compiled_ir_inputs {
                        parts.push(uo.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string());
                    }
                    parts.push(
                        rt_input_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("")
                            .to_string(),
                    );
                    for co in &compiled_c_inputs {
                        parts.push(co.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string());
                    }
                    parts.push(format!(
                        "L:{:?}|l:{:?}|fw:{:?}|http:{}|sync:{}|gpu:{}",
                        opts.link_dirs,
                        all_link_libs,
                        all_link_frameworks,
                        uses_http,
                        uses_sync,
                        is_target_gpu_bundle
                    ));
                    let joined = parts.join("\n");
                    let bkey = sha256_hex_parts(&[joined.as_bytes()]);
                    cd.join(format!("bin_{}_{}__{}.out", prog_bucket, flags_tag, &bkey[..24]))
                })
            } else {
                None
            };
            if let Some(ref cbin) = cached_bin_path
                && cbin.is_file()
            {
                taut_syntax::cache::touch_if_stale(cbin);
                let _ = fs::remove_file(output_path);
                fs::copy(cbin, output_path).map_err(|e| e.to_string())?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(output_path, fs::Permissions::from_mode(0o755));
                }
                Ok(())
            } else {
                cmd.args(["-o", output_path.to_str().unwrap()]);
                let out = cmd
                    .output()
                    .map_err(|e| format!("failed to invoke LLVM clang: {}", e))?;
                if !out.status.success() {
                    Err(format!(
                        "LLVM clang compilation failed:\nstdout: {}\nstderr: {}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    ))
                } else {
                    if let Some(ref cbin) = cached_bin_path {
                        let tmp_bin = cbin.with_extension(format!("{}.tmp", pid));
                        if fs::copy(output_path, &tmp_bin).is_ok() {
                            let _ = fs::rename(&tmp_bin, cbin);
                        }
                    }
                    Ok(())
                }
            }
            }
        }
    };

    let _ = fs::remove_file(&tmp_ll);
    let _ = fs::remove_file(&tmp_rt);
    for p in &temp_objs_to_clean {
        let _ = fs::remove_file(p);
    }
    res?;

    if let Some((ref fbin, ref fmeta)) = fast_bin_paths {
        let total_units = (cached_objects + compiled_objects).max(1);
        let tmp_fb = fbin.with_extension(format!("{}.{}.tmp", pid, seq));
        if fs::copy(output_path, &tmp_fb).is_ok() {
            let _ = fs::rename(&tmp_fb, fbin);
            let tmp_fm = fmeta.with_extension(format!("{}.{}.tmp", pid, seq));
            if fs::write(&tmp_fm, format!("{} {}", total_ir_bytes, total_units)).is_ok() {
                let _ = fs::rename(&tmp_fm, fmeta);
            }
        }
    }

    let binary_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
    Ok(BuildArtifact {
        output_path: output_path.display().to_string(),
        llvm_ir_bytes: total_ir_bytes,
        binary_bytes,
        opt_level: opt_flag.to_string(),
        cached_objects,
        compiled_objects,
    })
}

/// Returns true if LLVM's `lli` JIT executor is available on PATH (e.g. Homebrew LLVM 22).
pub fn has_llvm_lli() -> bool {
    static HAS_LLI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS_LLI.get_or_init(|| {
        Command::new("lli")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn resolve_dylib_for_lli(lib: &str, link_dirs: &[String]) -> Option<PathBuf> {
    let fname = format!("lib{}.dylib", lib);
    for dir in link_dirs {
        let p = Path::new(dir).join(&fname);
        if p.exists() {
            return Some(p);
        }
    }
    for sys_dir in ["/opt/homebrew/lib", "/usr/local/lib", "/usr/lib"] {
        let p = Path::new(sys_dir).join(&fname);
        if p.exists() {
            return Some(p);
        }
    }
    // On modern macOS, system dylibs (e.g. libsqlite3.dylib, libcurl.dylib) live inside the
    // dyld shared cache so Path::exists() is false, yet dlopen("/usr/lib/libX.dylib") succeeds.
    Some(PathBuf::from(format!("/usr/lib/{}", fname)))
}

fn build_or_get_cached_rt_bc(rt_c: &str, pid: u32, seq: u64) -> Result<PathBuf, String> {
    let mut rt_hash: u64 = 0xcbf29ce484222325;
    for &b in rt_c.as_bytes() {
        rt_hash ^= b as u64;
        rt_hash = rt_hash.wrapping_mul(0x100000001b3);
    }
    let cache_bc = std::env::temp_dir().join(format!("taut_rt_cache_lli_{:016x}.bc", rt_hash));
    if !cache_bc.exists() {
        let tmp_c = std::env::temp_dir().join(format!("taut_rt_bc_{}_{}.c", pid, seq));
        let tmp_bc = std::env::temp_dir().join(format!("taut_rt_bc_{}_{}.bc", pid, seq));
        fs::write(&tmp_c, rt_c).map_err(|e| e.to_string())?;
        let out = Command::new("clang")
            .args([
                "-O1",
                "-DTAUT_LLI_MODE=1",
                "-emit-llvm",
                "-c",
                tmp_c.to_str().unwrap(),
                "-o",
                tmp_bc.to_str().unwrap(),
            ])
            .output()
            .map_err(|e| format!("clang -emit-llvm failed: {}", e))?;
        let _ = fs::remove_file(&tmp_c);
        if !out.status.success() {
            let _ = fs::remove_file(&tmp_bc);
            return Err(format!(
                "clang -emit-llvm for runtime failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let _ = fs::rename(&tmp_bc, &cache_bc);
    }
    Ok(cache_bc)
}

/// Runs a C driver file linked against a Taut library program via `lli` (fast macOS test mode)
/// or executes `native_bin` directly when `TAUT_TEST_NATIVE_EXEC=1` or on non-macOS hosts.
pub fn run_c_driver_against_taut_lib_for_test(
    taut_lib: &Program,
    c_main_path: &Path,
    native_bin: &Path,
    opts: &BuildOptions,
) -> Result<std::process::Output, String> {
    let use_lli = cfg!(target_os = "macos")
        && std::env::var("TAUT_TEST_NATIVE_EXEC").as_deref() != Ok("1")
        && has_llvm_lli();
    if !use_lli {
        return Command::new(native_bin)
            .output()
            .map_err(|e| format!("failed to run {}: {}", native_bin.display(), e));
    }
    let pid = std::process::id();
    let seq = AOT_TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let ir = emit_llvm_ir_with_build_options(taut_lib, opts)?;
    if ir_uses_sync_runtime(&ir) {
        return Command::new(native_bin)
            .output()
            .map_err(|e| format!("failed to run {}: {}", native_bin.display(), e));
    }
    let tmp_ll = std::env::temp_dir().join(format!("taut_lli_lib_{}_{}.ll", pid, seq));
    let tmp_c_bc = std::env::temp_dir().join(format!("taut_lli_cdrv_{}_{}.bc", pid, seq));
    fs::write(&tmp_ll, &ir).map_err(|e| e.to_string())?;
    let cc = Command::new("clang")
        .args([
            "-O1",
            "-emit-llvm",
            "-c",
            c_main_path.to_str().unwrap(),
            "-o",
            tmp_c_bc.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("clang -emit-llvm c_driver failed: {}", e))?;
    if !cc.status.success() {
        let _ = fs::remove_file(&tmp_ll);
        return Err(format!(
            "clang -emit-llvm c_driver failed:\n{}",
            String::from_utf8_lossy(&cc.stderr)
        ));
    }
    let mut rt_src = String::from(taut_aot_runtime_c());
    if ir_uses_systems_core(&ir) {
        rt_src.push_str(TAUT_AOT_SYSTEMS_CORE_C);
    }
    let rt_bc = build_or_get_cached_rt_bc(&rt_src, pid, seq)?;
    let out = Command::new("lli")
        .arg(format!("--extra-module={}", tmp_ll.display()))
        .arg(format!("--extra-module={}", rt_bc.display()))
        .arg(&tmp_c_bc)
        .output()
        .map_err(|e| format!("lli failed: {}", e));
    let _ = fs::remove_file(&tmp_ll);
    let _ = fs::remove_file(&tmp_c_bc);
    out
}

/// Compiles a Taut program to a real native binary with `clang` (verifying full IR emission,
/// optimization, and native linking) and executes it for test verification.
/// On macOS, executes the exact emitted LLVM IR + cached C runtime bitcode through LLVM's `lli`
/// ORC JIT (unless `TAUT_TEST_NATIVE_EXEC=1`), bypassing the ~4.3s/binary macOS `syspolicyd`
/// first-launch scan while preserving 100% real ARM64 LLVM execution and native `clang` link verification.
pub fn compile_and_run_for_test(
    program: &Program,
    bin_path: &Path,
    opts: &BuildOptions,
) -> Result<(BuildArtifact, std::process::Output), String> {
    let use_lli = cfg!(target_os = "macos")
        && std::env::var("TAUT_TEST_NATIVE_EXEC").as_deref() != Ok("1")
        && has_llvm_lli();

    let pid = std::process::id();
    let seq = AOT_TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let tmp_keep_ll = if use_lli && opts.emit_ll_path.is_none() {
        Some(std::env::temp_dir().join(format!("taut_lli_prog_{}_{}.ll", pid, seq)))
    } else {
        None
    };
    let mut build_opts = opts.clone();
    if let Some(p) = &tmp_keep_ll {
        build_opts.emit_ll_path = Some(p.clone());
    }

    // 1. Always verify full real native compilation & linking with `clang`!
    let art = compile_with_options(program, bin_path, &build_opts)?;

    if !use_lli {
        let out = Command::new(bin_path)
            .output()
            .map_err(|e| format!("failed to execute {}: {}", bin_path.display(), e))?;
        let _ = fs::remove_file(bin_path);
        return Ok((art, out));
    }

    // 2. Execute the exact emitted LLVM IR + cached runtime bitcode via `lli` (20-40ms in parallel!).
    let ll_path = build_opts.emit_ll_path.as_ref().unwrap();
    let ir = fs::read_to_string(ll_path).map_err(|e| e.to_string())?;
    let uses_os = ir_uses_os_syscalls(&ir);
    let uses_http = ir_uses_http_syscalls(&ir);
    let uses_sync = ir_uses_sync_runtime(&ir);
    let uses_net = ir_uses_net_runtime(&ir);
    let uses_sys_core = ir_uses_systems_core(&ir);

    if uses_sync {
        // Multithreaded Biased RC uses native Mach-O TLS (`__thread taut_tls_owner_tid`),
        // which LLVM ORC JIT (`lli`) does not emulate; run the already-compiled native binary!
        let out = Command::new(bin_path)
            .output()
            .map_err(|e| format!("failed to execute {}: {}", bin_path.display(), e))?;
        let _ = fs::remove_file(bin_path);
        if let Some(p) = &tmp_keep_ll {
            let _ = fs::remove_file(p);
        }
        return Ok((art, out));
    }

    let aot_rt = taut_aot_runtime_c();
    let mut rt_c = String::with_capacity(aot_rt.len() + 16384);
    if uses_sync {
        rt_c.push_str("#define TAUT_THREAD_SAFE 1\n#define TAUT_USE_SYNC 1\n");
    }
    rt_c.push_str(aot_rt);
    if uses_sys_core {
        rt_c.push_str(TAUT_AOT_SYSTEMS_CORE_C);
    }
    if uses_sync {
        rt_c.push_str(TAUT_AOT_SYNC_C);
    }
    if uses_net {
        rt_c.push_str(TAUT_AOT_NET_C);
    }
    if uses_os {
        rt_c.push_str(TAUT_AOT_OS_C);
    }
    if uses_http {
        rt_c.push_str(TAUT_AOT_HTTP_C);
    }
    if uses_os {
        rt_c.push_str(TAUT_AOT_MAIN_CLI_C);
    } else {
        rt_c.push_str(TAUT_AOT_MAIN_STATS_C);
    }

    let rt_bc = build_or_get_cached_rt_bc(&rt_c, pid, seq)?;

    let mut extra_bcs: Vec<PathBuf> = Vec::new();
    for (idx, csrc) in opts.extra_c_sources.iter().enumerate() {
        let ebc = std::env::temp_dir().join(format!("taut_lli_ex_{}_{}_{}.bc", pid, seq, idx));
        let co = Command::new("clang")
            .args([
                "-O1",
                "-emit-llvm",
                "-c",
                csrc.to_str().unwrap(),
                "-o",
                ebc.to_str().unwrap(),
            ])
            .output()
            .map_err(|e| format!("clang -emit-llvm extra C failed: {}", e))?;
        if !co.status.success() {
            let _ = fs::remove_file(bin_path);
            if let Some(p) = &tmp_keep_ll {
                let _ = fs::remove_file(p);
            }
            return Err(format!(
                "clang -emit-llvm ({}) failed:\n{}",
                csrc.display(),
                String::from_utf8_lossy(&co.stderr)
            ));
        }
        extra_bcs.push(ebc);
    }

    // Collect `@ffi.link("lib")` libraries + load `crypto` before `ssl` for clean symbol resolution.
    let mut all_libs: Vec<String> = Vec::new();
    for item in &program.items {
        let attrs_opt = match item {
            Item::ExternFn(ef) => Some(&ef.attrs),
            Item::Fn(f) => Some(&f.attrs),
            _ => None,
        };
        if let Some(attrs) = attrs_opt {
            for lib in extract_link_libs(attrs) {
                if !all_libs.contains(&lib) {
                    all_libs.push(lib);
                }
            }
        }
    }
    for lib in &opts.link_libs {
        if !all_libs.contains(lib) {
            all_libs.push(lib.clone());
        }
    }
    if uses_http && !all_libs.iter().any(|l| l == "curl") {
        all_libs.push("curl".into());
    }
    all_libs.sort_by_key(|l| if l == "crypto" { 0 } else if l == "ssl" { 1 } else { 2 });

    let mut lli = Command::new("lli");
    for lib in &all_libs {
        if let Some(dylib) = resolve_dylib_for_lli(lib, &opts.link_dirs) {
            lli.arg(format!("--dlopen={}", dylib.display()));
        }
    }
    lli.arg(format!("--extra-module={}", ll_path.display()));
    for ebc in &extra_bcs {
        lli.arg(format!("--extra-module={}", ebc.display()));
    }
    lli.arg(&rt_bc);

    let out = lli
        .output()
        .map_err(|e| format!("failed to run lli: {}", e))?;

    let _ = fs::remove_file(bin_path);
    if let Some(p) = &tmp_keep_ll {
        let _ = fs::remove_file(p);
    }
    for ebc in &extra_bcs {
        let _ = fs::remove_file(ebc);
    }
    Ok((art, out))
}

/// Computes a short deterministic tag of the LLVM function symbol names defined in `unit_ir`.
/// Repos that monomorphize identical generic instantiations produce the same tag (100% cache
/// sharing), while distinct instantiations (e.g. `Map[Text, Int]` vs `Map[Int, Float]`) land in
/// separate GC buckets and never evict each other.
fn unit_def_sym_tag(unit_ir: &str) -> String {
    let mut syms: Vec<&str> = Vec::new();
    for line in unit_ir.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("define ") {
            if let Some(at_pos) = trimmed.find('@') {
                let after = &trimmed[at_pos + 1..];
                if let Some(lparen) = after.find('(') {
                    syms.push(&after[..lparen]);
                }
            }
        }
    }
    syms.sort_unstable();
    taut_syntax::cache::short_stable_tag(&syms.join("\n"))
}

