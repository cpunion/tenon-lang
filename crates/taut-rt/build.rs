fn main() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        return;
    }

    // 1. Unified C11 Perceus RC core runtime (single source of truth shared with LLVM AOT).
    let perceus_core = "c/taut_perceus_core.c";
    println!("cargo:rerun-if-changed={perceus_core}");
    let mut core_build = cc::Build::new();
    core_build
        .file(perceus_core)
        .define("TAUT_JIT_RUNTIME", None)
        .define("TAUT_THREAD_SAFE", None);
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        core_build.flag_if_supported("-std=c11");
    }
    core_build.compile("taut_perceus_core");

    // 2. Portable GPU linear+ReLU native runtime.
    let source = "../../std/gpu/native/linear_relu.m";
    println!("cargo:rerun-if-changed={source}");
    let cuda = "../../std/gpu/native/linear_cuda.c";
    println!("cargo:rerun-if-changed={cuda}");
    let mut build = cc::Build::new();
    build.file(cuda);
    if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
        build.flag("-fobjc-arc");
        for framework in ["Metal", "Foundation"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    } else {
        // Build the portable branch as C even when the host compiler has no Objective-C frontend.
        let out =
            std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("linear_relu.c");
        std::fs::copy(source, &out).expect("copy portable graph runtime");
        build.file(out).compile("taut_linear_relu");
        return;
    }
    build.file(source).compile("taut_linear_relu");
}
