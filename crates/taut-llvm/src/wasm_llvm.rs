//! Full-Featured Taut -> Standalone Binary WebAssembly (`wasm32-unknown-unknown`) Compiler
//! backed by LLVM 22 + `wasm-ld` + Freestanding Zero-Libc Perceus Linear-Memory C Runtime.
//!
//! Compiles 100% of Taut (`Record`, `Enum`, `List`, `Map`, `Text`, `Bytes`, `Json`, `Date`,
//! closures, `dyn` interfaces, `while`, `match`, refinements) directly into a self-contained
//! `.wasm` binary with Perceus `live_objects == 0` tracking and JS/TS linear-memory string bridge.

use crate::llvm_aot::{BuildArtifact, BuildOptions, emit_llvm_ir_and_prepared};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use taut_syntax::*;

static WASM_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

const TAUT_WASM32_RUNTIME_C: &str = include_str!("../runtime/c/taut_wasm32_rt.c");

fn sanitize_wasm_sym(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

/// Checks if LLVM `clang` + `wasm-ld` support compiling full `wasm32-unknown-unknown` binaries.
pub fn has_llvm_wasm32_toolchain() -> bool {
    Command::new("wasm-ld")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Compiles ANY full-featured Taut program (Records, Enums, Lists, Text, Dates, closures,
/// `dyn` interfaces, refinements) to a standalone `.wasm` binary using LLVM 22 `wasm32-unknown-unknown`
/// + `wasm-ld` + freestanding Perceus linear-memory runtime.
pub fn compile_program_to_wasm32_llvm(
    program: &Program,
    output_wasm: &Path,
    opts: &BuildOptions,
) -> Result<BuildArtifact, String> {
    let mut wopts = opts.clone();
    wopts.target_triple = Some("wasm32-unknown-unknown".into());
    wopts.debug_info = false;
    let (mut ir, prepared) = emit_llvm_ir_and_prepared(program, &wopts)?;
    // On wasm32, C `memcmp` takes 32-bit `size_t` (i32), while `__tn_text_eq` passes `i64 %la`.
    // Route through `taut_memcmp_i64(ptr, ptr, i64)` so wasm-ld has zero signature mismatches!
    ir = ir
        .replace("declare i32 @memcmp(ptr, ptr, i64)", "declare i32 @taut_memcmp_i64(ptr, ptr, i64)")
        .replace("call i32 @memcmp(ptr %ba, ptr %bb, i64 %la)", "call i32 @taut_memcmp_i64(ptr %ba, ptr %bb, i64 %la)");

    // Collect exported `pub fn`s and `main` so C wrappers can re-export them with Wasm `export_name`.
    let mut exports_c = String::new();
    for item in &prepared.program.items {
        if let Item::Fn(f) = item {
            if (f.is_pub || f.name == "main")
                && !f.is_ghost
                && !f.is_async
                && !f.is_test
                && f.type_params.is_empty()
            {
                let sym = sanitize_wasm_sym(&f.name);
                let internal_sig = format!("define internal i64 @taut_fn_{}(", sym);
                let external_sig = format!("define i64 @taut_fn_{}(", sym);
                ir = ir.replace(&internal_sig, &external_sig);

                let export_name = f
                    .attrs
                    .iter()
                    .find(|a| a.name == "ffi.export")
                    .and_then(|a| a.args.first())
                    .and_then(|a| match &a.value.kind {
                        ExprKind::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| f.name.clone());
                let c_params: Vec<String> = (0..f.params.len())
                    .map(|i| format!("int64_t a{}", i))
                    .collect();
                let c_args: Vec<String> = (0..f.params.len()).map(|i| format!("a{}", i)).collect();
                let decl_params = if c_params.is_empty() {
                    "void".into()
                } else {
                    c_params.join(", ")
                };
                exports_c.push_str(&format!(
                    "extern int64_t taut_fn_{}({});\n__attribute__((export_name(\"{}\")))\nint64_t __wasm_export_{}({}) {{ return taut_fn_{}({}); }}\n",
                    sym,
                    decl_params,
                    export_name,
                    sym,
                    decl_params,
                    sym,
                    c_args.join(", ")
                ));
            }
        }
    }

    let is_wasi = opts
        .target_triple
        .as_deref()
        .is_some_and(|t| t.contains("wasi"));
    let has_main = program
        .items
        .iter()
        .any(|it| matches!(it, Item::Fn(f) if f.name == "main"));
    if is_wasi && has_main {
        exports_c.push_str(
            "__attribute__((export_name(\"_start\")))\nvoid _start(void) { (void)taut_fn_main(); }\n",
        );
    }

    let seq = WASM_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!("taut_wasm_llvm_{}_{}", std::process::id(), seq));
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("failed to create wasm tmp dir: {}", e))?;
    let ll_path = tmp_dir.join("module.ll");
    let exports_c_path = tmp_dir.join("exports.c");
    fs::write(&ll_path, &ir).map_err(|e| format!("failed to write wasm IR: {}", e))?;
    fs::write(
        &exports_c_path,
        format!("#include <stdint.h>\n{}\n", exports_c),
    )
    .map_err(|e| format!("failed to write wasm exports C: {}", e))?;

    if let Some(parent) = output_wasm.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let opt_flag = format!("-{}", opts.opt_level.trim_start_matches('-'));

    // Content-addressed cache for the freestanding Wasm32 Perceus runtime object (`runtime.o`)!
    let mut rt_hash: u64 = 0xcbf29ce484222325;
    for &b in TAUT_WASM32_RUNTIME_C.as_bytes() {
        rt_hash ^= b as u64;
        rt_hash = rt_hash.wrapping_mul(0x100000001b3);
    }
    let wasm_rt_cache = std::env::temp_dir().join(format!(
        "taut_wasm_rt_cache_{:016x}_{}_simd128.o",
        rt_hash,
        opts.opt_level.trim_start_matches('-')
    ));
    let rt_obj_arg = if !wasm_rt_cache.exists() {
        let rt_c_path = tmp_dir.join("runtime.c");
        let rt_tmp_o = tmp_dir.join("runtime.o");
        fs::write(&rt_c_path, TAUT_WASM32_RUNTIME_C)
            .map_err(|e| format!("failed to write wasm runtime C: {}", e))?;
        let built = Command::new("clang")
            .arg("--target=wasm32-unknown-unknown")
            .arg("-msimd128")
            .arg(&opt_flag)
            .arg("-fno-math-errno")
            .arg("-c")
            .arg(&rt_c_path)
            .arg("-o")
            .arg(&rt_tmp_o)
            .output()
            .is_ok_and(|o| o.status.success());
        if built {
            let _ = fs::rename(&rt_tmp_o, &wasm_rt_cache);
        }
        if wasm_rt_cache.exists() {
            wasm_rt_cache.clone()
        } else {
            rt_c_path
        }
    } else {
        wasm_rt_cache.clone()
    };

    // The Wasm instruction set implements sqrt directly. Link only the required
    // math routines from a Wasm libc archive for the transcendental operations.
    let needs_libm = ["exp", "cos", "sin", "pow", "tanh"].iter().any(|op| {
        ir.contains(&format!("call i64 @taut_gpu_{op}("))
    });
    let mut clang = Command::new("clang");
    if needs_libm {
        clang.arg("--target=wasm32-wasi");
        if let Some(sysroot) = std::env::var_os("WASI_SYSROOT") {
            clang.arg("--sysroot").arg(sysroot);
        }
    } else {
        clang.arg("--target=wasm32-unknown-unknown");
    }
    clang.arg(&opt_flag)
        .arg("-msimd128")
        .arg("-fno-math-errno")
        .arg("-nostdlib")
        .arg("-Wl,--no-entry")
        .arg("-Wl,--export-dynamic")
        .arg("-Wl,--allow-undefined")
        .arg("-Wl,--gc-sections")
        .arg("-Wno-override-module")
        .arg(&ll_path)
        .arg(&rt_obj_arg)
        .arg(&exports_c_path);
    if needs_libm {
        clang.args(["-static", "-lm", "-lc"]);
    }
    let clang_out = clang.arg("-o")
        .arg(output_wasm)
        .output()
        .map_err(|e| format!("failed to invoke clang wasm32: {}", e))?;

    let _ = fs::remove_dir_all(&tmp_dir);
    if !clang_out.status.success() {
        return Err(format!(
            "clang wasm32 link failed:{}\n{}",
            if needs_libm { " scalar math needs a Wasm libc/libm sysroot (WASI_SYSROOT)" } else { "" },
            String::from_utf8_lossy(&clang_out.stderr)
        ));
    }

    let binary_bytes = fs::metadata(output_wasm).map(|m| m.len()).unwrap_or(0);
    Ok(BuildArtifact {
        output_path: output_wasm.display().to_string(),
        llvm_ir_bytes: ir.len(),
        binary_bytes,
        opt_level: opts.opt_level.clone(),
        cached_objects: 0,
        compiled_objects: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_llvm_wasm32_compiles_records_enums_lists_text_and_runs_zero_leaks_in_v8() {
        if !has_llvm_wasm32_toolchain() {
            return;
        }
        let src = r#"
pub record Order {
    id    Int where self > 0
    price Int where self >= 1 && self <= 100000
    qty   Int where self > 0
}

pub enum Side {
    Buy(Int)
    Sell(Int)
}

pub pure fn notional(o Order) Int {
    o.price * o.qty
}

pub fn eval_batch() Int {
    let o1 = Order { id = 1, price = 250, qty = 4 }
    let o2 = Order { id = 2, price = 100, qty = 3 }
    let xs = [notional(o1), notional(o2)]
    let s Side = Buy(xs[0] + xs[1])
    let tag = "taut" ++ "-wasm32"
    let base = match s {
        Buy(v) => v
        Sell(v) => -v
    }
    base + len(tag)
}

pub fn greet(name Text) Text {
    "Hello, " ++ name ++ "!"
}

pub fn main() Int {
    eval_batch()
}
"#;
        let prog = taut_syntax::parse(src).unwrap();
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

        let out_wasm = std::env::temp_dir().join(format!("taut_full_wasm32_{}.wasm", std::process::id()));
        let mut opts = BuildOptions::default();
        opts.apply_verified_mir(&rep.mir);
        let art = compile_program_to_wasm32_llvm(&prog, &out_wasm, &opts).unwrap();
        assert!(art.binary_bytes > 100);

        if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
            let js = format!(
                r#"
const fs = require('fs');
const bytes = fs.readFileSync({});
(async () => {{
  const {{ instance }} = await WebAssembly.instantiate(bytes, {{}});
  const ex = instance.exports;
  const r1 = ex.main();
  const r2 = ex.eval_batch();
  // Roundtrip UTF-8 Text through Wasm32 linear memory bridge!
  const msg = Buffer.from("Taut", "utf8");
  const ptr = ex.taut_wasm_alloc_bytes(msg.length);
  new Uint8Array(ex.memory.buffer, ptr, msg.length).set(msg);
  const hIn = ex.taut_wasm_text_from_mem(ptr, msg.length);
  const hOut = ex.greet(hIn);
  const outPtr = ex.taut_wasm_text_ptr(hOut);
  const outLen = ex.taut_wasm_text_len(hOut);
  const greeted = Buffer.from(ex.memory.buffer, outPtr, outLen).toString("utf8");
  ex.taut_wasm_rc_dec(hIn);
  ex.taut_wasm_rc_dec(hOut);
  const live = ex.taut_wasm_live_objects();
  console.log(JSON.stringify({{ r1: Number(r1), r2: Number(r2), greeted, live: Number(live) }}));
}})();
"#,
                format!("{:?}", out_wasm.to_string_lossy())
            );
            let run = Command::new("node").args(["-e", &js]).output().unwrap();
            let stdout = String::from_utf8_lossy(&run.stdout);
            assert!(
                run.status.success()
                    && stdout.contains("\"r1\":1311")
                    && stdout.contains("\"r2\":1311")
                    && stdout.contains("\"greeted\":\"Hello, Taut!\"")
                    && stdout.contains("\"live\":0"),
                "full LLVM Wasm32 V8 test failed: stdout={} stderr={}",
                stdout,
                String::from_utf8_lossy(&run.stderr)
            );
        }
        let _ = fs::remove_file(&out_wasm);
    }

    #[test]
    fn full_llvm_wasm32_simd_v128_executes_in_v8_zero_leaks() {
        if !has_llvm_wasm32_toolchain() {
            return;
        }
        let src = r#"
pub fn simd_wasm_eval() Int {
    let a = simd_f32x4_new(1.0 as Float32, 2.0 as Float32, 3.0 as Float32, 4.0 as Float32)
    let b = simd_f32x4_new(5.0 as Float32, 6.0 as Float32, 7.0 as Float32, 8.0 as Float32)
    let c = (a + b) * simd_f32x4_splat(2.0 as Float32) - a
    let s4 = simd_f32x4_reduce_sum(c) as Int

    let v8 = simd_f32x8_from_halves(a, b)
    let w8 = simd_f32x8_splat(2.0 as Float32)
    let d8 = simd_f32x8_dot(v8, w8) as Int

    let txt = "012345\"789\\bcdef"
    let mq = simd_bytes_cmpeq_mask16(txt, 0, 34)
    let mb = simd_bytes_cmpeq_mask16(txt, 0, 92)
    let u = simd_u8x16_load_bytes(txt, 0)
    let mu = simd_u8x16_cmpeq_mask(u, 34)
    // s4=62, d8=72, ctz(mq)=6, ctz(mb)=10, (mu==mq)=1 => 151
    s4 + d8 + ctz(mq) + ctz(mb) + (if mu == mq { 1 } else { 0 })
}

pub fn main() Int {
    simd_wasm_eval()
}
"#;
        let prog = taut_syntax::parse(src).unwrap();
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

        let out_wasm = std::env::temp_dir().join(format!("taut_wasm32_simd128_{}.wasm", std::process::id()));
        let mut opts = BuildOptions::default();
        opts.opt_level = "O2".into();
        opts.apply_verified_mir(&rep.mir);
        let art = compile_program_to_wasm32_llvm(&prog, &out_wasm, &opts).unwrap();
        assert!(art.binary_bytes > 100);
        // Verify WebAssembly v128 SIMD opcode prefix (0xFD) is emitted in the compiled .wasm binary!
        let wasm_bytes = fs::read(&out_wasm).unwrap();
        assert!(
            wasm_bytes.contains(&0xFDu8),
            "expected native WebAssembly v128 SIMD instructions (0xFD prefix) in compiled .wasm"
        );

        if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
            let js = format!(
                r#"
const fs = require('fs');
const bytes = fs.readFileSync({});
(async () => {{
  const {{ instance }} = await WebAssembly.instantiate(bytes, {{}});
  const ex = instance.exports;
  const r = Number(ex.main());
  const live = Number(ex.taut_wasm_live_objects());
  console.log(JSON.stringify({{ r, live }}));
}})();
"#,
                format!("{:?}", out_wasm.to_string_lossy())
            );
            let run = Command::new("node").args(["-e", &js]).output().unwrap();
            let stdout = String::from_utf8_lossy(&run.stdout);
            assert!(
                run.status.success()
                    && stdout.contains("\"r\":151")
                    && stdout.contains("\"live\":0"),
                "Wasm32 v128 SIMD V8 test failed: stdout={} stderr={}",
                stdout,
                String::from_utf8_lossy(&run.stderr)
            );
        }
        let _ = fs::remove_file(&out_wasm);
    }
}
