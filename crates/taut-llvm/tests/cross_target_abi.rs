//! Structural Cross-Target Object & ABI Verification (Android AArch64 ELF64 + Windows ARM64/x86_64 COFF).
//!
//! Verifies real machine-code object emission, ELF64/COFF header machine architectures,
//! `@ffi.export` symbol presence, and Kotlin/JNI binding generation.

use std::fs;
use std::process::Command;
use taut_llvm::bindings::emit_kotlin_bindings;
use taut_llvm::llvm_aot::{BuildOptions, OutputKind, compile_with_options};
use taut_llvm::targets::resolve_target;
use taut_syntax::parse;
use taut_verify::check_program;

fn has_clang() -> bool {
    Command::new("clang")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn bytes_contain_ascii(haystack: &[u8], needle: &str) -> bool {
    let nb = needle.as_bytes();
    haystack.windows(nb.len()).any(|w| w == nb)
}

#[test]
fn cross_target_android_aarch64_elf64_and_windows_coff_abi_headers_and_symbols() {
    if !has_clang() {
        return;
    }
    let src = r#"
import std.ffi

@ffi.export
pub pure fn taut_cross_add(a Int, b Int) Int {
    a + b
}

@ffi.export
pub pure fn taut_cross_mul_f32(x Float32, y Float32) Float32 {
    x * y
}
"#;
    let prog = parse(src).expect("parse cross-target FFI program");
    let rep = check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // 1. Kotlin/Android JNI bindings check
    let kt = emit_kotlin_bindings(&prog, "com.taut.mobile");
    assert!(
        kt.contains("package com.taut.mobile")
            && kt.contains("taut_cross_add")
            && kt.contains("taut_cross_mul_f32"),
        "Kotlin bindings missing expected package/exports:\n{}",
        kt
    );

    let tmp_dir = std::env::temp_dir().join(format!("taut_cross_abi_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // 2. Android AArch64 ELF64 object (EM_AARCH64 = 183 = 0x00B7)
    let android_obj = tmp_dir.join("android_aarch64.o");
    let android_opts = BuildOptions {
        opt_level: "O2".into(),
        output_kind: OutputKind::Object,
        resolved_target: Some(resolve_target("aarch64-linux-android").expect("android target")),
        ..Default::default()
    };
    compile_with_options(&prog, &android_obj, &android_opts).expect("compile Android AArch64 ELF64");
    let elf = fs::read(&android_obj).expect("read Android ELF64");
    assert!(elf.len() >= 64, "ELF64 object too small");
    assert_eq!(&elf[0..4], b"\x7fELF", "invalid ELF magic");
    assert_eq!(elf[4], 2, "expected ELFCLASS64");
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    assert_eq!(e_machine, 183, "expected EM_AARCH64 (183), got {}", e_machine);
    assert!(
        bytes_contain_ascii(&elf, "taut_cross_add"),
        "Android ELF64 missing exported symbol `taut_cross_add`"
    );

    // 3. Windows ARM64 COFF object (IMAGE_FILE_MACHINE_ARM64 = 0xAA64)
    let win_arm_obj = tmp_dir.join("win_arm64.obj");
    let win_arm_opts = BuildOptions {
        opt_level: "O2".into(),
        output_kind: OutputKind::Object,
        resolved_target: Some(resolve_target("aarch64-pc-windows-msvc").expect("win arm64 target")),
        ..Default::default()
    };
    compile_with_options(&prog, &win_arm_obj, &win_arm_opts).expect("compile Windows ARM64 COFF");
    let coff_arm = fs::read(&win_arm_obj).expect("read Windows ARM64 COFF");
    assert!(coff_arm.len() >= 20, "COFF object too small");
    let m_arm = u16::from_le_bytes([coff_arm[0], coff_arm[1]]);
    assert_eq!(
        m_arm, 0xAA64,
        "expected IMAGE_FILE_MACHINE_ARM64 (0xAA64), got 0x{:04X}",
        m_arm
    );
    assert!(
        bytes_contain_ascii(&coff_arm, "taut_cross_add"),
        "Windows ARM64 COFF missing exported symbol `taut_cross_add`"
    );

    // 4. Windows x86_64 COFF object (IMAGE_FILE_MACHINE_AMD64 = 0x8664)
    let win_x64_obj = tmp_dir.join("win_x64.obj");
    let win_x64_opts = BuildOptions {
        opt_level: "O2".into(),
        output_kind: OutputKind::Object,
        resolved_target: Some(resolve_target("x86_64-pc-windows-msvc").expect("win x64 target")),
        ..Default::default()
    };
    compile_with_options(&prog, &win_x64_obj, &win_x64_opts).expect("compile Windows x64 COFF");
    let coff_x64 = fs::read(&win_x64_obj).expect("read Windows x64 COFF");
    assert!(coff_x64.len() >= 20, "COFF object too small");
    let m_x64 = u16::from_le_bytes([coff_x64[0], coff_x64[1]]);
    assert_eq!(
        m_x64, 0x8664,
        "expected IMAGE_FILE_MACHINE_AMD64 (0x8664), got 0x{:04X}",
        m_x64
    );
    assert!(
        bytes_contain_ascii(&coff_x64, "taut_cross_add"),
        "Windows x64 COFF missing exported symbol `taut_cross_add`"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}
