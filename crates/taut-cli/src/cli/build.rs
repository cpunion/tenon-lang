use super::common::{load_and_parse, verify_program_cached};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub(crate) fn cmd_build_wasm(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: taut build-wasm <app.taut> [-o <out.wasm>]");
        return ExitCode::from(2);
    };
    let out_path = args
        .windows(2)
        .find(|w| w[0] == "-o")
        .map(|w| w[1].as_str())
        .unwrap_or("target/taut_client_store.wasm");

    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let emit_ts = args
        .windows(2)
        .find(|w| w[0] == "--emit-ts")
        .map(|w| PathBuf::from(&w[1]));
    let (report, _cache_hit) = verify_program_cached(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`.", file);
        return ExitCode::from(1);
    }
    if let Some(ts_path) = &emit_ts {
        let ts = taut_llvm::bindings::emit_typescript_bindings(&prog);
        if let Some(parent) = ts_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Err(e) = fs::write(ts_path, ts) {
            eprintln!("failed to write `{}`: {}", ts_path.display(), e);
            return ExitCode::from(1);
        }
        println!("Emitted TypeScript Wasm bindings -> `{}`", ts_path.display());
    }
    let Some(manifest) = report.manifest else {
        // General-purpose Taut -> standalone `.wasm` compilation!
        let bytes = match taut_llvm::wasm_general::compile_program_to_wasm(&prog) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("general wasm32 compilation failed: {}", e);
                return ExitCode::from(1);
            }
        };
        if let Some(parent) = Path::new(out_path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(e) = fs::write(out_path, &bytes) {
            eprintln!("failed to write `{}`: {}", out_path, e);
            return ExitCode::from(1);
        }
        println!(
            "Compiled general Wasm32 `{}` -> `{}` ({} bytes, {} proofs verified)",
            file,
            out_path,
            bytes.len(),
            report.proofs.len()
        );
        return ExitCode::SUCCESS;
    };

    let coalesce_ms = manifest
        .subscribers
        .iter()
        .find(|s| s.kind == "client")
        .and_then(|s| s.coalesce_ms)
        .unwrap_or(33) as u32;
    let debounce_cards_ms = manifest
        .subscribers
        .iter()
        .find(|s| s.kind == "client")
        .and_then(|s| s.debounce_cards_ms)
        .unwrap_or(100) as u32;
    let anti_join = manifest.views.iter().any(|v| v.uses_anti_join_overlay);

    let bytes = taut_wasm_client::compile_wasm_client_store(
        taut_wasm_client::WasmClientConfig {
            coalesce_ms,
            anti_join,
            debounce_cards_ms,
        },
    );
    if let Some(parent) = Path::new(out_path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(e) = fs::write(out_path, &bytes) {
        eprintln!("failed to write `{}`: {}", out_path, e);
        return ExitCode::from(1);
    }
    println!(
        "Compiled `{}` -> `{}` ({} bytes, coalesce={}ms, debounce_cards={}ms, anti_join={})",
        file,
        out_path,
        bytes.len(),
        coalesce_ms,
        debounce_cards_ms,
        anti_join
    );
    ExitCode::SUCCESS
}

pub(crate) fn cmd_targets(_args: &[String]) -> ExitCode {
    let list = taut_llvm::targets::list_builtin_targets();
    println!("Taut Declarative Cross-Compilation Targets ({} built-in; custom `.json` with `inherits` & raw LLVM triples also supported):", list.len());
    println!(
        "  {:<22} {:<10} {:<30} {:<12} {}",
        "TARGET", "CATEGORY", "LLVM TRIPLE", "RUNTIME", "DESCRIPTION"
    );
    println!("  {}", "-".repeat(104));
    for t in list {
        println!(
            "  {:<22} {:<10} {:<30} {:<12} {}",
            t.name,
            t.category,
            t.llvm_target,
            if t.freestanding { "freestanding" } else { "hosted" },
            t.description
        );
    }
    println!("\nUsage examples:");
    println!("  taut build app.taut --target linux-x86_64 --lib obj -o app_linux_x64.o");
    println!("  taut build examples/showcase/taut_llm_server.taut --target linux-x86_64-cuda -o taut_llm_server_cuda");
    println!("  taut build fw.taut  --target esp32c3 --lib static -o libfw_esp32c3.a");
    println!("  taut build fw.taut  --target rp2040 --lib static -o libfw_rp2040.a");
    println!("  taut build mod.taut --target targets/custom_board.json --lib obj -o mod.o");
    ExitCode::SUCCESS
}

fn to_pascal_case(s: &str) -> String {
    let mut out = String::new();
    let mut upper = true;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            if upper {
                out.push(c.to_ascii_uppercase());
                upper = false;
            } else {
                out.push(c);
            }
        } else {
            upper = true;
        }
    }
    if out.is_empty() { "TautLib".into() } else { out }
}

struct PythonBuildConfig {
    includes: Vec<String>,
    gil_disabled: bool,
    ext_suffix: String,
}

fn detect_python_config(explicit_py: Option<&str>) -> PythonBuildConfig {
    let env_py = env::var("TAUT_PYTHON").ok().filter(|s| !s.trim().is_empty());
    let chosen_py = explicit_py.map(|s| s.to_string()).or(env_py);
    let query_py = |exe: &str| -> Option<PythonBuildConfig> {
        let out = std::process::Command::new(exe)
            .args([
                "-c",
                "import sysconfig; print(sysconfig.get_path('include') or ''); print(sysconfig.get_config_var('Py_GIL_DISABLED') or 0); print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout);
        let mut lines = s.lines();
        let inc = lines.next().unwrap_or("").trim().to_string();
        let gil_dis = lines.next().unwrap_or("0").trim() == "1";
        let ext_suf = lines.next().unwrap_or(".so").trim().to_string();
        if inc.is_empty() {
            return None;
        }
        Some(PythonBuildConfig {
            includes: vec![format!("-I{}", inc)],
            gil_disabled: gil_dis,
            ext_suffix: if ext_suf.is_empty() { ".so".into() } else { ext_suf },
        })
    };

    if let Some(ref py) = chosen_py {
        if let Some(cfg) = query_py(py) {
            return cfg;
        }
    }
    if let Some(cfg) = query_py("python3") {
        return cfg;
    }
    for tool in ["python3-config", "/opt/homebrew/bin/python3-config"] {
        if let Ok(out) = std::process::Command::new(tool).arg("--includes").output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                let flags: Vec<String> = s.split_whitespace().map(|x| x.to_string()).collect();
                if !flags.is_empty() {
                    return PythonBuildConfig {
                        includes: flags,
                        gil_disabled: false,
                        ext_suffix: ".so".into(),
                    };
                }
            }
        }
    }
    PythonBuildConfig {
        includes: Vec::new(),
        gil_disabled: false,
        ext_suffix: ".so".into(),
    }
}

fn detect_jdk_include_dirs() -> Vec<PathBuf> {
    let mut homes: Vec<PathBuf> = Vec::new();
    if let Ok(jh) = std::env::var("JAVA_HOME") {
        homes.push(PathBuf::from(jh));
    }
    if let Ok(out) = std::process::Command::new("/usr/libexec/java_home").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                homes.push(PathBuf::from(s));
            }
        }
    }
    for cand in [
        "/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home",
        "/usr/local/opt/openjdk/libexec/openjdk.jdk/Contents/Home",
        "/usr/lib/jvm/default-java",
    ] {
        homes.push(PathBuf::from(cand));
    }
    for home in homes {
        let inc = home.join("include");
        if inc.join("jni.h").exists() {
            let mut dirs = vec![inc.clone()];
            for sub in ["darwin", "linux", "win32"] {
                let sd = inc.join(sub);
                if sd.exists() {
                    dirs.push(sd);
                }
            }
            return dirs;
        }
    }
    Vec::new()
}

fn run_polyglot_export(
    prog: &taut_syntax::Program,
    file: &str,
    export_spec: &str,
    export_dir: &Path,
    base_opts: &taut_llvm::llvm_aot::BuildOptions,
) -> Result<(), String> {
    fs::create_dir_all(export_dir).map_err(|e| e.to_string())?;
    let mod_stem = Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("taut_mod");
    let mod_name: String = mod_stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    let class_name = to_pascal_case(&mod_name);

    let wants: Vec<String> = export_spec
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let want_all = wants.iter().any(|w| w == "all");
    let has = |k: &str| want_all || wants.iter().any(|w| w == k);

    // 1. Always build core verified static library `lib<mod>.a` + C ABI header `<mod>.h`
    let static_lib_path = export_dir.join(format!("lib{}.a", mod_name));
    let header_path = export_dir.join(format!("{}.h", mod_name));
    let mut lib_opts = base_opts.clone();
    lib_opts.output_kind = taut_llvm::llvm_aot::OutputKind::StaticLib;
    lib_opts.emit_header_path = Some(header_path.clone());
    let art = taut_llvm::llvm_aot::compile_with_options(prog, &static_lib_path, &lib_opts)?;
    let abi_path = export_dir.join(format!("{}.abi.json", mod_name));
    fs::write(&abi_path, taut_llvm::polyglot::emit_abi_json(prog, &mod_name))
        .map_err(|e| e.to_string())?;
    println!(
        "  [core]   `{}` ({} bytes) + `{}` + `{}`",
        static_lib_path.display(),
        art.binary_bytes,
        header_path.display(),
        abi_path.display()
    );

    let is_macos = cfg!(target_os = "macos");
    let opt_flag = match base_opts.opt_level.as_str() {
        "O0" | "-O0" => "-O0",
        "O1" | "-O1" => "-O1",
        "O2" | "-O2" => "-O2",
        _ => "-O3",
    };

    // 2. Python 3 Native C-API Extension (`.so` + `.pyi`, PEP 703 Free-Threaded No-GIL ready!)
    if has("python") || has("py") {
        let py_c = export_dir.join(format!("{}_pyext.c", mod_name));
        let py_i = export_dir.join(format!("{}.pyi", mod_name));
        let py_so = export_dir.join(format!("{}.so", mod_name));
        fs::write(&py_c, taut_llvm::polyglot::emit_python_c_ext(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        fs::write(&py_i, taut_llvm::polyglot::emit_python_pyi(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        let py_proj = export_dir.join("pyproject.toml");
        fs::write(&py_proj, taut_llvm::polyglot::emit_python_pyproject(&mod_name))
            .map_err(|e| e.to_string())?;
        let py_setup = export_dir.join("setup.py");
        fs::write(&py_setup, taut_llvm::polyglot::emit_python_setup_py(&mod_name))
            .map_err(|e| e.to_string())?;
        let py_manifest = export_dir.join("MANIFEST.in");
        fs::write(&py_manifest, taut_llvm::polyglot::emit_python_manifest_in(&mod_name))
            .map_err(|e| e.to_string())?;
        let py_cfg = detect_python_config(None);
        if !py_cfg.includes.is_empty() {
            let mut cmd = std::process::Command::new("clang");
            cmd.args([opt_flag, "-shared", "-fPIC"]);
            if py_cfg.gil_disabled {
                cmd.arg("-DPy_GIL_DISABLED=1");
            }
            for inc in &py_cfg.includes {
                cmd.arg(inc);
            }
            if is_macos {
                cmd.args(["-undefined", "dynamic_lookup"]);
            }
            cmd.args([
                py_c.to_str().unwrap(),
                static_lib_path.to_str().unwrap(),
                "-o",
                py_so.to_str().unwrap(),
            ]);
            if !is_macos {
                cmd.arg("-lpthread");
            }
            let out = cmd.output().map_err(|e| format!("clang python ext failed: {}", e))?;
            if !out.status.success() {
                return Err(format!(
                    "Python native extension build failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let sz = fs::metadata(&py_so).map(|m| m.len()).unwrap_or(0);
            if py_cfg.ext_suffix != ".so" {
                let abi_so = export_dir.join(format!("{}{}", mod_name, py_cfg.ext_suffix));
                let _ = fs::copy(&py_so, &abi_so);
            }
            let gil_tag = if py_cfg.gil_disabled { " [PEP 703 No-GIL]" } else { "" };
            println!(
                "  [python] `{}` ({} bytes native C-API `.so`{}) + `{}` + PEP 517 wheel (`pyproject.toml`, `setup.py`)",
                py_so.display(),
                sz,
                gil_tag,
                py_i.display()
            );
        } else {
            println!(
                "  [python] emitted `{}` + `{}` + PEP 517 wheel (`pyproject.toml`, `setup.py`) (install python3 headers to compile `.so`)",
                py_c.display(),
                py_i.display()
            );
        }
    }

    // 3. Node.js Zero-`node-gyp` N-API v8 Native Addon (`.node` + `.d.ts`)
    if has("node") || has("nodejs") || has("napi") {
        let napi_c = export_dir.join(format!("{}_napi.c", mod_name));
        let napi_dts = export_dir.join(format!("{}.d.ts", mod_name));
        let napi_node = export_dir.join(format!("{}.node", mod_name));
        fs::write(&napi_c, taut_llvm::polyglot::emit_napi_c_addon(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        fs::write(&napi_dts, taut_llvm::polyglot::emit_napi_dts(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        let mut cmd = std::process::Command::new("clang");
        cmd.args([opt_flag, "-shared", "-fPIC"]);
        if is_macos {
            cmd.args(["-undefined", "dynamic_lookup"]);
        }
        cmd.args([
            napi_c.to_str().unwrap(),
            static_lib_path.to_str().unwrap(),
            "-o",
            napi_node.to_str().unwrap(),
        ]);
        let out = cmd.output().map_err(|e| format!("clang N-API addon failed: {}", e))?;
        if !out.status.success() {
            return Err(format!(
                "Node.js N-API addon build failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let sz = fs::metadata(&napi_node).map(|m| m.len()).unwrap_or(0);
        println!(
            "  [node]   `{}` ({} bytes zero-node-gyp N-API `.node`) + `{}`",
            napi_node.display(),
            sz,
            napi_dts.display()
        );
    }

    // 4. Swift 6 (macOS / iOS) Native Wrapper + `module.modulemap`
    if has("swift") {
        let sw_path = export_dir.join(format!("{}.swift", class_name));
        let mm_path = export_dir.join("module.modulemap");
        fs::write(&sw_path, taut_llvm::polyglot::emit_swift_rich_bindings(prog))
            .map_err(|e| e.to_string())?;
        fs::write(
            &mm_path,
            taut_llvm::polyglot::emit_swift_modulemap(&mod_name, &format!("{}.h", mod_name)),
        )
        .map_err(|e| e.to_string())?;
        println!("  [swift]  `{}` + `{}`", sw_path.display(), mm_path.display());
    }

    // 5. Java & Kotlin / Android JNI Shared Library + Java/Kotlin Bindings
    if has("java") || has("kotlin") || has("android") || has("jni") {
        let jni_lib_stem = format!("{}_jni", mod_name);
        let jni_c = export_dir.join(format!("{}.c", jni_lib_stem));
        let java_src = export_dir.join(format!("{}.java", class_name));
        let kt_src = export_dir.join(format!("{}.kt", class_name));
        fs::write(&jni_c, taut_llvm::polyglot::emit_jni_c_bridge(prog, "", &class_name))
            .map_err(|e| e.to_string())?;
        fs::write(
            &java_src,
            taut_llvm::polyglot::emit_java_bindings(prog, "", &class_name, &jni_lib_stem),
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            &kt_src,
            taut_llvm::bindings::emit_kotlin_bindings(prog, "com.taut.generated"),
        )
        .map_err(|e| e.to_string())?;

        let jdk_incs = detect_jdk_include_dirs();
        if !jdk_incs.is_empty() {
            let dylib_ext = if is_macos { "dylib" } else { "so" };
            let jni_lib = export_dir.join(format!("lib{}.{}", jni_lib_stem, dylib_ext));
            let mut cmd = std::process::Command::new("clang");
            cmd.args([opt_flag, "-shared", "-fPIC"]);
            for d in &jdk_incs {
                cmd.arg(format!("-I{}", d.display()));
            }
            cmd.args([
                jni_c.to_str().unwrap(),
                static_lib_path.to_str().unwrap(),
                "-o",
                jni_lib.to_str().unwrap(),
            ]);
            let out = cmd.output().map_err(|e| format!("clang JNI build failed: {}", e))?;
            if !out.status.success() {
                return Err(format!(
                    "Java/Kotlin JNI library build failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let sz = fs::metadata(&jni_lib).map(|m| m.len()).unwrap_or(0);
            println!(
                "  [jni]    `{}` ({} bytes) + `{}` + `{}`",
                jni_lib.display(),
                sz,
                java_src.display(),
                kt_src.display()
            );
        } else {
            println!(
                "  [jni]    emitted `{}` + `{}` + `{}` (set JAVA_HOME to compile JNI library)",
                jni_c.display(),
                java_src.display(),
                kt_src.display()
            );
        }
    }

    // 6. C++17 RAII Header
    if has("cpp") || has("c++") || has("cxx") {
        let hpp = export_dir.join(format!("{}.hpp", mod_name));
        fs::write(&hpp, taut_llvm::polyglot::emit_cpp_header(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        println!("  [cpp]    `{}`", hpp.display());
    }

    // 7. Safe Rust Wrapper
    if has("rust") || has("rs") {
        let rs = export_dir.join(format!("{}.rs", mod_name));
        fs::write(&rs, taut_llvm::polyglot::emit_rust_bindings(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        println!("  [rust]   `{}`", rs.display());
    }

    // 8. Zig Wrapper
    if has("zig") {
        let zg = export_dir.join(format!("{}.zig", mod_name));
        fs::write(&zg, taut_llvm::polyglot::emit_zig_bindings(prog))
            .map_err(|e| e.to_string())?;
        println!("  [zig]    `{}`", zg.display());
    }

    // 9. Go cgo Bindings
    if has("go") || has("golang") {
        let go_f = export_dir.join(format!("{}.go", mod_name));
        fs::write(
            &go_f,
            taut_llvm::bindings::emit_go_cgo_bindings(
                prog,
                &mod_name,
                &format!("{}.h", mod_name),
                &mod_name,
            ),
        )
        .map_err(|e| e.to_string())?;
        println!("  [go]     `{}`", go_f.display());
    }

    Ok(())
}

pub(crate) fn cmd_build_aot(args: &[String]) -> ExitCode {
    let mut file_arg: Option<String> = None;
    let mut out_bin = "target/taut_out".to_string();
    let mut opts = taut_llvm::llvm_aot::BuildOptions::default();
    let mut emit_mir: Option<PathBuf> = None;
    let mut emit_msl: Option<PathBuf> = None;
    let mut emit_wgsl: Option<PathBuf> = None;
    let mut emit_webgpu: Option<PathBuf> = None;
    let mut emit_cuda: Option<PathBuf> = None;
    let mut emit_spirv_glsl: Option<PathBuf> = None;
    let mut emit_stablehlo: Option<PathBuf> = None;
    let mut emit_mlir: Option<PathBuf> = None;
    let mut emit_ts: Option<PathBuf> = None;
    let mut emit_mjs: Option<PathBuf> = None;
    let mut emit_swift: Option<PathBuf> = None;
    let mut emit_kotlin: Option<PathBuf> = None;
    let mut emit_go: Option<PathBuf> = None;
    let mut emit_python: Option<PathBuf> = None;
    let mut emit_napi: Option<PathBuf> = None;
    let mut emit_cpp: Option<PathBuf> = None;
    let mut emit_jni: Option<PathBuf> = None;
    let mut emit_java: Option<PathBuf> = None;
    let mut emit_rust: Option<PathBuf> = None;
    let mut emit_zig: Option<PathBuf> = None;
    let mut emit_abi_json: Option<PathBuf> = None;
    let mut emit_modulemap: Option<PathBuf> = None;
    let mut export_langs: Option<String> = None;
    let mut export_dir: Option<PathBuf> = None;
    let mut report_size = false;
    let mut target_spec: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" if i + 1 < args.len() => {
                out_bin = args[i + 1].clone();
                i += 2;
            }
            "--emit-llvm" if i + 1 < args.len() => {
                opts.emit_ll_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-mir" if i + 1 < args.len() => {
                emit_mir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-msl" if i + 1 < args.len() => {
                emit_msl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-wgsl" if i + 1 < args.len() => {
                emit_wgsl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-webgpu" if i + 1 < args.len() => {
                emit_webgpu = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-cuda" if i + 1 < args.len() => {
                emit_cuda = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-spirv-glsl" if i + 1 < args.len() => {
                emit_spirv_glsl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-stablehlo" if i + 1 < args.len() => {
                emit_stablehlo = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-mlir" if i + 1 < args.len() => {
                emit_mlir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--gpu-opt" if i + 1 < args.len() => {
                // Safety: single-threaded CLI option setup before compilation
                unsafe { env::set_var("TAUT_GPU_OPT", &args[i + 1]); }
                i += 2;
            }
            "--emit-header" if i + 1 < args.len() => {
                opts.emit_header_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-abi-json" if i + 1 < args.len() => {
                emit_abi_json = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-ts" if i + 1 < args.len() => {
                emit_ts = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-mjs" if i + 1 < args.len() => {
                emit_mjs = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-swift" if i + 1 < args.len() => {
                emit_swift = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-kotlin" if i + 1 < args.len() => {
                emit_kotlin = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-go" if i + 1 < args.len() => {
                emit_go = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-python" if i + 1 < args.len() => {
                emit_python = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-napi" if i + 1 < args.len() => {
                emit_napi = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-cpp" if i + 1 < args.len() => {
                emit_cpp = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-jni" if i + 1 < args.len() => {
                emit_jni = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-java" if i + 1 < args.len() => {
                emit_java = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-rust" if i + 1 < args.len() => {
                emit_rust = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-zig" if i + 1 < args.len() => {
                emit_zig = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-modulemap" if i + 1 < args.len() => {
                emit_modulemap = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--export" if i + 1 < args.len() => {
                export_langs = Some(args[i + 1].clone());
                i += 2;
            }
            "--export-dir" if i + 1 < args.len() => {
                export_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--python" if i + 1 < args.len() => {
                // Safety: single-threaded CLI option setup before compilation
                unsafe { env::set_var("TAUT_PYTHON", &args[i + 1]); }
                i += 2;
            }
            "--opt" if i + 1 < args.len() => {
                opts.opt_level = args[i + 1].clone();
                i += 2;
            }
            "--lib" if i + 1 < args.len() => {
                opts.output_kind = match args[i + 1].as_str() {
                    "static" => taut_llvm::llvm_aot::OutputKind::StaticLib,
                    "shared" | "dylib" | "so" => taut_llvm::llvm_aot::OutputKind::SharedLib,
                    "obj" | "object" => taut_llvm::llvm_aot::OutputKind::Object,
                    other => {
                        eprintln!("unknown --lib kind `{}` (expected `static`, `shared`, or `obj`)", other);
                        return ExitCode::from(2);
                    }
                };
                i += 2;
            }
            "-g" | "--debug" => {
                opts.debug_info = true;
                i += 1;
            }
            "--size" => {
                opts.optimize_size = true;
                opts.opt_level = "Oz".into();
                i += 1;
            }
            "--strip" => {
                opts.strip_symbols = true;
                i += 1;
            }
            "--report-size" => {
                report_size = true;
                i += 1;
            }
            "--checked-overflow" => {
                opts.checked_overflow = true;
                i += 1;
            }
            "--target" if i + 1 < args.len() => {
                target_spec = Some(args[i + 1].clone());
                i += 2;
            }
            "--sysroot" if i + 1 < args.len() => {
                opts.sysroot = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--linker" if i + 1 < args.len() => {
                opts.linker = Some(args[i + 1].clone());
                i += 2;
            }
            "--pgo-gen" if i + 1 < args.len() => {
                opts.pgo_gen = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--pgo-use" if i + 1 < args.len() => {
                opts.pgo_use = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-l" if i + 1 < args.len() => {
                opts.link_libs.push(args[i + 1].clone());
                i += 2;
            }
            "-L" if i + 1 < args.len() => {
                opts.link_dirs.push(args[i + 1].clone());
                i += 2;
            }
            "--c-src" if i + 1 < args.len() => {
                opts.extra_c_sources.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            s if s.starts_with("-l") && s.len() > 2 => {
                opts.link_libs.push(s[2..].to_string());
                i += 1;
            }
            s if s.starts_with("-L") && s.len() > 2 => {
                opts.link_dirs.push(s[2..].to_string());
                i += 1;
            }
            s if !s.starts_with('-') && file_arg.is_none() => {
                file_arg = Some(s.to_string());
                i += 1;
            }
            other => {
                eprintln!("unknown build argument `{}`", other);
                return ExitCode::from(2);
            }
        }
    }
    let Some(file) = file_arg else {
        eprintln!(
            "usage: taut build <file.taut> [-o <out>] [--opt O3] [--target <name|triple|json>] [--lib static|shared|obj] [--export python|node|swift|java|kotlin|cpp|rust|zig|go|all] [--export-dir <dir>] [-g]"
        );
        return ExitCode::from(2);
    };

    if let Some(tspec) = &target_spec {
        match taut_llvm::targets::resolve_target(tspec) {
            Ok(rt) => {
                opts.target_triple = Some(rt.llvm_target.clone());
                opts.resolved_target = Some(rt);
            }
            Err(e) => {
                eprintln!("error: {}", e);
                return ExitCode::from(2);
            }
        }
    }
    if opts.output_kind == taut_llvm::llvm_aot::OutputKind::Executable
        && Path::new(&out_bin)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e == "o" || e == "obj")
    {
        opts.output_kind = taut_llvm::llvm_aot::OutputKind::Object;
    }

    let prog = match load_and_parse(&file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let (report, _cache_hit) = verify_program_cached(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`; refusing AOT build.", file);
        for d in &report.diagnostics {
            eprintln!("  error[{}] line {}: {}", d.code, d.span.line, d.message);
            for n in &d.notes {
                eprintln!("    note: {}", n);
            }
        }
        return ExitCode::from(1);
    }

    let mod_stem = Path::new(&file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("taut_mod")
        .to_string();
    let class_name = to_pascal_case(&mod_stem);

    if let Some(p) = &emit_ts {
        let _ = fs::write(p, taut_llvm::bindings::emit_typescript_bindings(&prog));
        println!("Emitted TypeScript bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_mjs {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let _ = fs::write(p, taut_llvm::bindings::emit_wasm_mjs_loader(&prog));
        println!("Emitted Wasm32 ESM Auto-Bridge -> `{}`", p.display());
    }
    if let Some(p) = &emit_swift {
        let _ = fs::write(p, taut_llvm::polyglot::emit_swift_rich_bindings(&prog));
        println!("Emitted Swift 6 Native Bridge -> `{}`", p.display());
    }
    if let Some(p) = &emit_modulemap {
        let hdr = opts
            .emit_header_path
            .as_ref()
            .and_then(|h| h.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| format!("{}.h", mod_stem));
        let _ = fs::write(p, taut_llvm::polyglot::emit_swift_modulemap(&mod_stem, &hdr));
        println!("Emitted Swift module.modulemap -> `{}`", p.display());
    }
    if let Some(p) = &emit_kotlin {
        let _ = fs::write(p, taut_llvm::bindings::emit_kotlin_bindings(&prog, "com.taut.generated"));
        println!("Emitted Kotlin bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_java {
        let _ = fs::write(
            p,
            taut_llvm::polyglot::emit_java_bindings(&prog, "", &class_name, &format!("{}_jni", mod_stem)),
        );
        println!("Emitted Java JNI class -> `{}`", p.display());
    }
    if let Some(p) = &emit_jni {
        let _ = fs::write(p, taut_llvm::polyglot::emit_jni_c_bridge(&prog, "", &class_name));
        println!("Emitted JNI C glue -> `{}`", p.display());
    }
    if let Some(p) = &emit_cpp {
        let _ = fs::write(p, taut_llvm::polyglot::emit_cpp_header(&prog, &mod_stem));
        println!("Emitted C++17 RAII header -> `{}`", p.display());
    }
    if let Some(p) = &emit_rust {
        let _ = fs::write(p, taut_llvm::polyglot::emit_rust_bindings(&prog, &mod_stem));
        println!("Emitted Safe Rust bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_zig {
        let _ = fs::write(p, taut_llvm::polyglot::emit_zig_bindings(&prog));
        println!("Emitted Zig FFI bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_abi_json {
        let _ = fs::write(p, taut_llvm::polyglot::emit_abi_json(&prog, &mod_stem));
        println!("Emitted ABI JSON manifest -> `{}`", p.display());
    }
    if let Some(dir) = &emit_python {
        let _ = fs::create_dir_all(dir);
        let c_p = dir.join(format!("{}_pyext.c", mod_stem));
        let i_p = dir.join(format!("{}.pyi", mod_stem));
        let _ = fs::write(&c_p, taut_llvm::polyglot::emit_python_c_ext(&prog, &mod_stem));
        let _ = fs::write(&i_p, taut_llvm::polyglot::emit_python_pyi(&prog, &mod_stem));
        println!("Emitted Python C-API extension -> `{}` + `{}`", c_p.display(), i_p.display());
    }
    if let Some(dir) = &emit_napi {
        let _ = fs::create_dir_all(dir);
        let c_p = dir.join(format!("{}_napi.c", mod_stem));
        let d_p = dir.join(format!("{}.d.ts", mod_stem));
        let _ = fs::write(&c_p, taut_llvm::polyglot::emit_napi_c_addon(&prog, &mod_stem));
        let _ = fs::write(&d_p, taut_llvm::polyglot::emit_napi_dts(&prog, &mod_stem));
        println!("Emitted Node-API v8 addon -> `{}` + `{}`", c_p.display(), d_p.display());
    }
    if let Some(p) = &emit_go {
        let hdr = opts
            .emit_header_path
            .as_ref()
            .and_then(|h| h.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "taut.h".into());
        let lib_stem = Path::new(&out_bin)
            .file_stem()
            .map(|s| s.to_string_lossy().trim_start_matches("lib").to_string())
            .unwrap_or_else(|| "taut".into());
        let _ = fs::write(
            p,
            taut_llvm::bindings::emit_go_cgo_bindings(&prog, "main", &hdr, &lib_stem),
        );
        println!("Emitted Go cgo bindings -> `{}`", p.display());
    }
    opts.apply_verified_mir(&report.mir);
    let ssa_mir = taut_mir::lower_program_to_ssa_mir(&prog, &report.mir.to_mir_hints());
    opts.apply_ssa_mir(&ssa_mir);

    if let Some(exp_spec) = &export_langs {
        let out_dir = export_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from(format!("target/export_{}", mod_stem)));
        println!(
            "Polyglot Export `{}` ({} proofs verified) -> `{}`:",
            file,
            report.proofs.len(),
            out_dir.display()
        );
        return match run_polyglot_export(&prog, &file, exp_spec, &out_dir, &opts) {
            Ok(()) => {
                println!("Polyglot Export Complete (all targets share deterministic Perceus RC, live_objects == 0).");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("Polyglot export failed: {}", e);
                ExitCode::from(1)
            }
        };
    }
    if let Some(p) = &emit_mir {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let _ = fs::write(p, taut_mir::format_mir(&ssa_mir));
        println!("Emitted Taut SSA/CFG MIR -> `{}`", p.display());
    }
    if [&emit_msl, &emit_cuda, &emit_stablehlo, &emit_wgsl, &emit_webgpu, &emit_spirv_glsl].iter().any(|p| p.is_some()) {
        if let Err(error) = taut_gpu::gpu_shader::validate_graph_export_precision(&report.mir) {
            eprintln!("{error}");
            return ExitCode::from(1);
        }
    }
    if let Some(p) = &emit_msl {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let msl = taut_gpu::gpu_shader::emit_msl(&prog, &report.mir);
        let _ = fs::write(p, &msl);
        println!("Emitted Apple Metal MSL ({} bytes) -> `{}`", msl.len(), p.display());
    }
    if let Some(p) = &emit_wgsl {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let wgsl = match taut_gpu::gpu_shader::emit_wgsl(&prog, &report.mir) {
            Ok(source) => source,
            Err(error) => { eprintln!("{error}"); return ExitCode::from(1); }
        };
        if let Err(error) = fs::write(p, &wgsl) { eprintln!("{}: {error}", p.display()); return ExitCode::from(1); }
        println!("Emitted WebGPU WGSL ({} bytes) -> `{}`", wgsl.len(), p.display());
    }
    if let Some(p) = &emit_cuda {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let cuda = taut_gpu::gpu_shader::emit_cuda(&prog, &report.mir);
        let _ = fs::write(p, &cuda);
        println!("Emitted NVIDIA CUDA C++/PTX ({} bytes) -> `{}`", cuda.len(), p.display());
    }
    if let Some(p) = &emit_spirv_glsl {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let glsl = taut_gpu::gpu_shader::emit_spirv_glsl(&prog, &report.mir);
        let _ = fs::write(p, &glsl);
        println!("Emitted Vulkan 1.3 GLSL/SPIR-V ({} bytes) -> `{}`", glsl.len(), p.display());
    }
    if let Some(p) = &emit_stablehlo {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mlir = match taut_gpu::gpu_shader::emit_stablehlo(&prog, &report.mir) {
            Ok(mlir) => mlir,
            Err(error) => { eprintln!("{error}"); return ExitCode::from(1); }
        };
        if let Err(error) = fs::write(p, &mlir) {
            eprintln!("could not write StableHLO to {}: {error}", p.display());
            return ExitCode::from(1);
        }
        println!("Emitted Google TPU / XLA StableHLO MLIR ({} bytes) -> `{}`", mlir.len(), p.display());
    }
    if let Some(p) = &emit_mlir {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mlir = taut_gpu::tile_ir::emit_mlir::emit_program_mlir(
            &prog,
            taut_gpu::tile_ir::GpuOptConfig::all(),
            taut_gpu::tile_ir::emit_mlir::GpuArchTarget::NvidiaHopperSm90,
        );
        if let Err(error) = fs::write(p, &mlir) {
            eprintln!("could not write MLIR to {}: {error}", p.display());
            return ExitCode::from(1);
        }
        println!("Emitted Pluggable Linalg+GPU MLIR ({} bytes) -> `{}`", mlir.len(), p.display());
    }
    if let Some(p) = &emit_webgpu {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mjs = match taut_gpu::gpu_shader::emit_webgpu_host_mjs(&prog, &report.mir) {
            Ok(source) => source,
            Err(error) => { eprintln!("{error}"); return ExitCode::from(1); }
        };
        if let Err(error) = fs::write(p, &mjs) { eprintln!("{}: {error}", p.display()); return ExitCode::from(1); }
        println!("Emitted Browser WebGPU ESM Host ({} bytes) -> `{}`", mjs.len(), p.display());
    }
    if opts.resolved_target.as_ref().is_some_and(|t| t.is_wasm()) {
        if taut_llvm::wasm_llvm::has_llvm_wasm32_toolchain() {
            return match taut_llvm::wasm_llvm::compile_program_to_wasm32_llvm(
                &prog,
                Path::new(&out_bin),
                &opts,
            ) {
                Ok(art) => {
                    println!(
                        "Wasm32 (Full LLVM + Perceus) Built `{}` -> `{}` ({} bytes, {} proofs verified)",
                        file,
                        art.output_path,
                        art.binary_bytes,
                        report.proofs.len()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Wasm32 LLVM build failed: {}", e);
                    ExitCode::from(1)
                }
            };
        }
        return match taut_llvm::wasm_general::compile_program_to_wasm(&prog) {
            Ok(bytes) => {
                if let Some(parent) = Path::new(&out_bin).parent() {
                    let _ = fs::create_dir_all(parent);
                }
                if let Err(e) = fs::write(&out_bin, &bytes) {
                    eprintln!("failed to write `{}`: {}", out_bin, e);
                    return ExitCode::from(1);
                }
                println!("Wasm32 Built `{}` -> `{}` ({} bytes, {} proofs verified)", file, out_bin, bytes.len(), report.proofs.len());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("Wasm32 build failed: {}", e);
                ExitCode::from(1)
            }
        };
    }

    if opts.build_cache_dir.is_none() {
        opts.build_cache_dir = Some(taut_syntax::cache::build_cache_dir());
    }

    match taut_llvm::llvm_aot::compile_with_options(&prog, Path::new(&out_bin), &opts) {
        Ok(art) => {
            let kind_str = match opts.output_kind {
                taut_llvm::llvm_aot::OutputKind::Executable => "native binary",
                taut_llvm::llvm_aot::OutputKind::StaticLib => "static library",
                taut_llvm::llvm_aot::OutputKind::SharedLib => "shared library",
                taut_llvm::llvm_aot::OutputKind::Object => "relocatable object",
            };
            let target_info = opts
                .resolved_target
                .as_ref()
                .map(|rt| format!(", target={}{}", rt.llvm_target, if rt.freestanding { " [freestanding]" } else { "" }))
                .unwrap_or_default();
            println!(
                "LLVM AOT Built `{}` -> `{}` ({} bytes {}, {} bytes LLVM IR, opt={}, debug={}{}, cache={}/{} obj, {} proofs verified, {} bounds checks eliminated, {} overflow-free ops)",
                file,
                art.output_path,
                art.binary_bytes,
                kind_str,
                art.llvm_ir_bytes,
                art.opt_level,
                opts.debug_info,
                target_info,
                art.cached_objects,
                art.cached_objects + art.compiled_objects,
                report.proofs.len(),
                report.mir.proved_safe_indices.len(),
                report.mir.proved_no_overflow.len()
            );
            if report_size {
                let bdir = opts
                    .build_cache_dir
                    .clone()
                    .unwrap_or_else(taut_llvm::llvm_aot::default_build_cache_dir);
                let vdir = taut_syntax::cache::verify_cache_dir();
                let (c_files, c_bytes) = taut_llvm::llvm_aot::cache_dir_stats(&bdir);
                let (v_files, v_bytes) = taut_llvm::llvm_aot::cache_dir_stats(&vdir);
                println!(
                    "Artifact Size Report:\n  output binary : {:>10} bytes ({:.1} KiB)  [opt={}, strip={}]\n  LLVM IR total : {:>10} bytes ({:.1} KiB)\n  obj cache     : {:>10} bytes ({:.1} KiB, {} files) in `{}`\n  verify cache  : {:>10} bytes ({:.1} KiB, {} files) in `{}`",
                    art.binary_bytes,
                    art.binary_bytes as f64 / 1024.0,
                    art.opt_level,
                    opts.strip_symbols || (opts.optimize_size && !opts.debug_info),
                    art.llvm_ir_bytes,
                    art.llvm_ir_bytes as f64 / 1024.0,
                    c_bytes,
                    c_bytes as f64 / 1024.0,
                    c_files,
                    bdir.display(),
                    v_bytes,
                    v_bytes as f64 / 1024.0,
                    v_files,
                    vdir.display()
                );
            }
            // Detached zero-latency post-build async GC (throttled by cooldown stamp).
            taut_syntax::cache::maybe_spawn_async_gc(&taut_syntax::cache::cache_root());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("LLVM AOT build failed: {}", e);
            ExitCode::from(1)
        }
    }
}

