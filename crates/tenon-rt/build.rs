fn main() {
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
        build.file(out).compile("tenon_linear_relu");
        return;
    }
    build.file(source).compile("tenon_linear_relu");
}
