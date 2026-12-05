pub mod bindings;
pub mod llvm_aot;
pub mod llvm_aot_rt;
pub mod llvm_runtime;
pub mod polyglot;
pub mod targets;
pub mod wasm_general;
pub mod wasm_llvm;

pub use llvm_aot::{compile_and_run_lowered_aot, emit_llvm_ir_from_lowered};
pub use taut_gpu::gpu_shader;
pub use taut_lower::{async_cfg, common, linear_graph, lower_interfaces};
pub use taut_lower::common::*;
pub use taut_rt::perceus;

#[cfg(all(test, unix))]
mod rt_asan_tests {
    use std::path::PathBuf;
    use std::process::Command;

    fn run_c_rt_harness(thread_safe: bool, jit_mode: bool) {
        let clang = Command::new("clang").arg("--version").output();
        if !matches!(clang, Ok(ref o) if o.status.success()) {
            return;
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let test_c = manifest_dir.join("runtime/c/test_rt_asan.c");
        let suffix = if jit_mode {
            "jit"
        } else if thread_safe {
            "mt"
        } else {
            "st"
        };
        let out_bin = std::env::temp_dir().join(format!(
            "taut_rt_asan_{}_{}",
            suffix,
            std::process::id()
        ));

        let mut cmd = Command::new("clang");
        cmd.arg("-std=c11")
            .arg("-O1")
            .arg("-g")
            .arg("-fsanitize=address,undefined")
            .arg("-fno-omit-frame-pointer")
            .arg(&test_c)
            .arg("-o")
            .arg(&out_bin)
            .arg("-lm");
        if jit_mode {
            cmd.arg("-DTAUT_JIT_RUNTIME");
        }
        if thread_safe {
            cmd.arg("-DTAUT_THREAD_SAFE").arg("-lpthread");
        }
        let compile = cmd.output().expect("failed to invoke clang");
        if !compile.status.success() {
            let stderr = String::from_utf8_lossy(&compile.stderr);
            // Only skip if the host toolchain lacks ASan/UBSan runtime libraries;
            // real C compilation errors in the runtime MUST fail the test.
            if stderr.contains("cannot find -lasan")
                || stderr.contains("libclang_rt.asan")
                || stderr.contains("unsupported option '-fsanitize")
            {
                return;
            }
            panic!(
                "clang ASan/UBSan compile failed (thread_safe={thread_safe}, jit_mode={jit_mode}):\n{stderr}"
            );
        }

        let mut run = Command::new(&out_bin);
        // On macOS arm64 LSan is unsupported; test_rt_asan.c explicitly asserts taut_rt_live_objects() == 0.
        #[cfg(target_os = "macos")]
        run.env("ASAN_OPTIONS", "detect_leaks=0");
        let res = run.output().expect("failed to run ASan/UBSan C runtime test");
        let _ = std::fs::remove_file(&out_bin);
        assert!(
            res.status.success(),
            "ASan/UBSan C runtime test failed (thread_safe={thread_safe}, jit_mode={jit_mode}):\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&res.stdout),
            String::from_utf8_lossy(&res.stderr)
        );
    }

    #[test]
    fn c_runtime_asan_ubsan_single_threaded() {
        run_c_rt_harness(false, false);
    }

    #[test]
    fn c_runtime_asan_ubsan_thread_safe() {
        run_c_rt_harness(true, false);
    }

    #[test]
    fn c_runtime_asan_ubsan_jit_mode() {
        run_c_rt_harness(true, true);
    }

    #[test]
    fn c_runtime_tsan_concurrency_and_reactor() {
        let clang = Command::new("clang").arg("--version").output();
        if !matches!(clang, Ok(ref o) if o.status.success()) {
            return;
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let test_c = manifest_dir.join("runtime/c/test_rt_tsan.c");
        let out_bin = std::env::temp_dir().join(format!(
            "taut_rt_tsan_{}",
            std::process::id()
        ));
        let compile = Command::new("clang")
            .args([
                "-std=c11",
                "-O1",
                "-g",
                "-fsanitize=thread",
                "-fno-omit-frame-pointer",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-function",
                "-Wno-unused-parameter",
                "-lpthread",
            ])
            .arg(&test_c)
            .arg("-o")
            .arg(&out_bin)
            .output()
            .expect("failed to invoke clang for TSan test");
        if !compile.status.success() {
            let stderr = String::from_utf8_lossy(&compile.stderr);
            if stderr.contains("cannot find -ltsan")
                || stderr.contains("libclang_rt.tsan")
                || stderr.contains("unsupported option '-fsanitize")
            {
                return;
            }
            panic!("clang TSan compile failed:\n{stderr}");
        }
        let res = Command::new(&out_bin)
            .output()
            .expect("failed to run TSan C runtime harness");
        let _ = std::fs::remove_file(&out_bin);
        assert!(
            res.status.success(),
            "TSan C runtime concurrency/reactor test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&res.stdout),
            String::from_utf8_lossy(&res.stderr)
        );
    }

    #[test]
    fn c_runtime_freestanding_and_wasm32_clang_wall_clean() {
        let clang = Command::new("clang").arg("--version").output();
        if !matches!(clang, Ok(ref o) if o.status.success()) {
            return;
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

        let fs_c = manifest_dir.join("runtime/c/taut_freestanding_rt.c");
        let fs_out = Command::new("clang")
            .args(["-std=c11", "-ffreestanding", "-Wall", "-Werror", "-fsyntax-only"])
            .arg(&fs_c)
            .output()
            .expect("failed to invoke clang on taut_freestanding_rt.c");
        assert!(
            fs_out.status.success(),
            "taut_freestanding_rt.c failed clang -Wall -Werror -fsyntax-only:\n{}",
            String::from_utf8_lossy(&fs_out.stderr)
        );

        let wasm_c = manifest_dir.join("runtime/c/taut_wasm32_rt.c");
        let wasm_out = Command::new("clang")
            .args([
                "--target=wasm32-unknown-unknown",
                "-std=c11",
                "-ffreestanding",
                "-Wall",
                "-Werror",
                "-fsyntax-only",
            ])
            .arg(&wasm_c)
            .output()
            .expect("failed to invoke clang on taut_wasm32_rt.c");
        if !wasm_out.status.success() {
            let stderr = String::from_utf8_lossy(&wasm_out.stderr);
            if stderr.contains("unable to create target")
                || stderr.contains("unknown target triple")
            {
                return;
            }
            panic!(
                "taut_wasm32_rt.c failed clang --target=wasm32-unknown-unknown -Wall -Werror -fsyntax-only:\n{stderr}"
            );
        }
    }
}
