pub mod bindings;
pub mod llvm_aot;
pub mod llvm_aot_rt;
pub mod llvm_runtime;
pub mod polyglot;
pub mod targets;
pub mod wasm_general;
pub mod wasm_llvm;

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
}
