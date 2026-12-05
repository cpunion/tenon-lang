//! Declarative Cross-Compilation Target Specification Engine (inspired by `llgo/targets`).
//!
//! Supports composable JSON target files (`targets/*.json`) with recursive `"inherits"` merging
//! across Desktop/Server (macOS/Linux/Windows x86_64/arm64/riscv64), Mobile (iOS/Android),
//! WebAssembly (wasm32-wasi / freestanding), and Bare-Metal Embedded MCUs (ARM Cortex-M0/M4/M7,
//! RP2040, STM32F4, RISC-V ESP32-C3, AVR).

use serde::Deserialize;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct RawTargetSpec {
    #[serde(default)]
    pub inherits: Vec<String>,
    pub llvm_target: Option<String>,
    pub cpu: Option<String>,
    pub features: Option<String>,
    pub os: Option<String>,
    pub arch: Option<String>,
    pub pointer_bits: Option<u32>,
    pub freestanding: Option<bool>,
    pub linker: Option<String>,
    pub binary_format: Option<String>,
    pub flash_method: Option<String>,
    pub linkerscript: Option<String>,
    #[serde(default)]
    pub build_tags: Vec<String>,
    #[serde(default)]
    pub cflags: Vec<String>,
    #[serde(default)]
    pub ldflags: Vec<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ResolvedTarget {
    pub name: String,
    pub llvm_target: String,
    pub cpu: Option<String>,
    pub features: Option<String>,
    pub os: String,
    pub arch: String,
    pub pointer_bits: u32,
    pub freestanding: bool,
    pub linker: Option<String>,
    pub binary_format: String,
    pub flash_method: Option<String>,
    pub linkerscript: Option<String>,
    pub build_tags: Vec<String>,
    pub cflags: Vec<String>,
    pub ldflags: Vec<String>,
    pub description: String,
}

impl ResolvedTarget {
    pub fn is_wasm(&self) -> bool {
        self.arch == "wasm32" || self.llvm_target.starts_with("wasm32")
    }

    pub fn is_apple(&self) -> bool {
        self.llvm_target.contains("apple") || matches!(self.os.as_str(), "macos" | "ios" | "darwin")
    }

    pub fn is_windows(&self) -> bool {
        self.os == "windows" || self.llvm_target.contains("windows")
    }

    pub fn is_host(&self) -> bool {
        let host_os = std::env::consts::OS;
        let host_arch = std::env::consts::ARCH;
        let same_os = (host_os == "macos" && (self.os == "macos" || self.os == "darwin"))
            || (host_os == "linux" && self.os == "linux")
            || (host_os == "windows" && self.os == "windows");
        let same_arch = (host_arch == "aarch64" && (self.arch == "arm64" || self.arch == "aarch64"))
            || (host_arch == "x86_64" && self.arch == "x86_64")
            || (host_arch == "riscv64" && self.arch == "riscv64");
        same_os && same_arch && !self.freestanding
    }

    /// Clang codegen flags for compiling LLVM IR / C sources to this target.
    pub fn clang_compile_args(&self) -> Vec<String> {
        let mut args = vec![format!("--target={}", self.llvm_target)];
        if let Some(cpu) = &self.cpu {
            if !cpu.is_empty() && cpu != "generic" && !self.arch.starts_with("riscv") && self.arch != "x86_64" {
                args.push(format!("-mcpu={}", cpu));
            } else if self.arch == "x86_64" && !cpu.is_empty() && cpu != "generic" {
                args.push(format!("-march={}", cpu));
            }
        }
        if self.freestanding {
            args.push("-ffreestanding".into());
            args.push("-DTAUT_FREESTANDING=1".into());
        }
        for f in &self.cflags {
            if !args.contains(f) {
                args.push(f.clone());
            }
        }
        args
    }
}

pub struct TargetSummary {
    pub name: String,
    pub llvm_target: String,
    pub category: &'static str,
    pub freestanding: bool,
    pub description: String,
}

const BUILTIN_TARGETS: &[(&str, &'static str, &str)] = &[
    // Desktop / Server
    ("macos-arm64", "desktop", include_str!("../../../targets/macos-arm64.json")),
    ("macos-x86_64", "desktop", include_str!("../../../targets/macos-x86_64.json")),
    ("linux-x86_64", "desktop", include_str!("../../../targets/linux-x86_64.json")),
    ("linux-x86_64-cuda", "gpu-server", include_str!("../../../targets/linux-x86_64-cuda.json")),
    ("linux-x86_64-rocm", "gpu-server", include_str!("../../../targets/linux-x86_64-rocm.json")),
    ("linux-x86_64-vulkan", "gpu-server", include_str!("../../../targets/linux-x86_64-vulkan.json")),
    ("linux-arm64", "desktop", include_str!("../../../targets/linux-arm64.json")),
    ("linux-riscv64", "desktop", include_str!("../../../targets/linux-riscv64.json")),
    ("windows-x86_64", "desktop", include_str!("../../../targets/windows-x86_64.json")),
    ("windows-x86_64-cuda", "gpu-server", include_str!("../../../targets/windows-x86_64-cuda.json")),
    ("windows-x86_64-rocm", "gpu-server", include_str!("../../../targets/windows-x86_64-rocm.json")),
    ("windows-x86_64-vulkan", "gpu-server", include_str!("../../../targets/windows-x86_64-vulkan.json")),
    ("windows-arm64", "desktop", include_str!("../../../targets/windows-arm64.json")),
    // Mobile
    ("ios-arm64", "mobile", include_str!("../../../targets/ios-arm64.json")),
    ("ios-sim-arm64", "mobile", include_str!("../../../targets/ios-sim-arm64.json")),
    ("android-arm64", "mobile", include_str!("../../../targets/android-arm64.json")),
    ("android-x86_64", "mobile", include_str!("../../../targets/android-x86_64.json")),
    // WebAssembly
    ("wasm32-wasi", "wasm", include_str!("../../../targets/wasm32-wasi.json")),
    ("wasm32-freestanding", "wasm", include_str!("../../../targets/wasm32-freestanding.json")),
    // Embedded / Bare-Metal (inspired by llgo/targets)
    ("cortex-m", "embedded-base", include_str!("../../../targets/cortex-m.json")),
    ("cortex-m0", "embedded", include_str!("../../../targets/cortex-m0.json")),
    ("cortex-m4", "embedded", include_str!("../../../targets/cortex-m4.json")),
    ("cortex-m7", "embedded", include_str!("../../../targets/cortex-m7.json")),
    ("rp2040", "embedded", include_str!("../../../targets/rp2040.json")),
    ("stm32f4", "embedded", include_str!("../../../targets/stm32f4.json")),
    ("riscv32", "embedded", include_str!("../../../targets/riscv32.json")),
    ("esp32c3", "embedded", include_str!("../../../targets/esp32c3.json")),
    ("avr-arduino", "embedded", include_str!("../../../targets/avr-arduino.json")),
];

fn load_raw_spec(name_or_path: &str, extra_dir: Option<&Path>) -> Option<RawTargetSpec> {
    // 1. Direct JSON file path
    let p = Path::new(name_or_path);
    if p.extension().and_then(|e| e.to_str()) == Some("json") && p.exists() {
        let text = fs::read_to_string(p).ok()?;
        return serde_json::from_str(&text).ok();
    }
    // 2. Directory lookup (`extra_dir/<name>.json`, `./targets/<name>.json`, `$TAUT_TARGETS_DIR/<name>.json`)
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = extra_dir {
        dirs.push(d.to_path_buf());
    }
    if let Ok(env_d) = std::env::var("TAUT_TARGETS_DIR") {
        dirs.push(PathBuf::from(env_d));
    }
    dirs.push(PathBuf::from("targets"));
    for dir in dirs {
        let cand = dir.join(format!("{}.json", name_or_path));
        if cand.exists() {
            if let Ok(text) = fs::read_to_string(&cand) {
                if let Ok(raw) = serde_json::from_str::<RawTargetSpec>(&text) {
                    return Some(raw);
                }
            }
        }
    }
    // 3. Embedded built-in target specs
    for &(bname, _, json_src) in BUILTIN_TARGETS {
        if bname == name_or_path {
            return serde_json::from_str(json_src).ok();
        }
    }
    None
}

fn merge_spec_recursive(
    name: &str,
    extra_dir: Option<&Path>,
    visited: &mut BTreeSet<String>,
) -> Result<RawTargetSpec, String> {
    if !visited.insert(name.to_string()) {
        return Err(format!("cyclic target inheritance involving `{}`", name));
    }
    let child = load_raw_spec(name, extra_dir)
        .ok_or_else(|| format!("unknown target spec `{}`", name))?;
    let mut merged = RawTargetSpec::default();
    for parent_name in &child.inherits {
        let parent = merge_spec_recursive(parent_name, extra_dir, visited)?;
        apply_overlay(&mut merged, parent);
    }
    apply_overlay(&mut merged, child);
    Ok(merged)
}

fn apply_overlay(dst: &mut RawTargetSpec, src: RawTargetSpec) {
    if src.llvm_target.is_some() { dst.llvm_target = src.llvm_target; }
    if src.cpu.is_some() { dst.cpu = src.cpu; }
    if src.features.is_some() { dst.features = src.features; }
    if src.os.is_some() { dst.os = src.os; }
    if src.arch.is_some() { dst.arch = src.arch; }
    if src.pointer_bits.is_some() { dst.pointer_bits = src.pointer_bits; }
    if src.freestanding.is_some() { dst.freestanding = src.freestanding; }
    if src.linker.is_some() { dst.linker = src.linker; }
    if src.binary_format.is_some() { dst.binary_format = src.binary_format; }
    if src.flash_method.is_some() { dst.flash_method = src.flash_method; }
    if src.linkerscript.is_some() { dst.linkerscript = src.linkerscript; }
    if src.description.is_some() { dst.description = src.description; }
    for t in src.build_tags {
        if !dst.build_tags.contains(&t) { dst.build_tags.push(t); }
    }
    for f in src.cflags {
        if !dst.cflags.contains(&f) { dst.cflags.push(f); }
    }
    for f in src.ldflags {
        if !dst.ldflags.contains(&f) { dst.ldflags.push(f); }
    }
}

/// Resolves a target name (e.g. `linux-x86_64`, `esp32c3`, `rp2040`, `ios-arm64`), a `.json` file path,
/// or a raw LLVM target triple (e.g. `aarch64-unknown-linux-musl`).
pub fn resolve_target(spec: &str) -> Result<ResolvedTarget, String> {
    let norm = match spec {
        "wasm32" | "wasi" | "wasm32-wasip2" => "wasm32-wasi",
        "darwin-arm64" => "macos-arm64",
        "darwin-x86_64" => "macos-x86_64",
        "linux-aarch64" => "linux-arm64",
        "android-aarch64" => "android-arm64",
        "windows-aarch64" => "windows-arm64",
        other => other,
    };
    let extra_dir = Path::new(norm).parent().filter(|p| !p.as_os_str().is_empty());
    let mut visited = BTreeSet::new();
    if let Ok(raw) = merge_spec_recursive(norm, extra_dir, &mut visited) {
        let llvm_target = raw
            .llvm_target
            .ok_or_else(|| format!("target `{}` missing `llvm-target`", norm))?;
        let os = raw.os.unwrap_or_else(|| infer_os(&llvm_target));
        let arch = raw.arch.unwrap_or_else(|| infer_arch(&llvm_target));
        let freestanding = raw.freestanding.unwrap_or(os == "none" || os == "baremetal");
        let pointer_bits = raw.pointer_bits.unwrap_or_else(|| infer_ptr_bits(&arch));
        return Ok(ResolvedTarget {
            name: norm.to_string(),
            llvm_target,
            cpu: raw.cpu,
            features: raw.features,
            os,
            arch,
            pointer_bits,
            freestanding,
            linker: raw.linker,
            binary_format: raw.binary_format.unwrap_or_else(|| "native".into()),
            flash_method: raw.flash_method,
            linkerscript: raw.linkerscript,
            build_tags: raw.build_tags,
            cflags: raw.cflags,
            ldflags: raw.ldflags,
            description: raw.description.unwrap_or_default(),
        });
    }

    // Fallback: treat any hyphenated string as a raw LLVM target triple
    if spec.contains('-') {
        let os = infer_os(spec);
        let arch = infer_arch(spec);
        let freestanding = os == "none" || os == "baremetal";
        return Ok(ResolvedTarget {
            name: spec.to_string(),
            llvm_target: spec.to_string(),
            cpu: None,
            features: None,
            os,
            arch: arch.clone(),
            pointer_bits: infer_ptr_bits(&arch),
            freestanding,
            linker: None,
            binary_format: "native".into(),
            flash_method: None,
            linkerscript: None,
            build_tags: Vec::new(),
            cflags: Vec::new(),
            ldflags: Vec::new(),
            description: "Raw LLVM target triple".into(),
        });
    }

    Err(format!(
        "unknown target `{}` (run `taut targets` to list built-in targets or pass a `.json` / LLVM triple)",
        spec
    ))
}

fn infer_os(triple: &str) -> String {
    if triple.contains("ios") { "ios".into() }
    else if triple.contains("darwin") || triple.contains("macos") { "macos".into() }
    else if triple.contains("android") { "android".into() }
    else if triple.contains("linux") { "linux".into() }
    else if triple.contains("windows") { "windows".into() }
    else if triple.contains("wasi") { "wasi".into() }
    else if triple.contains("none") || triple.contains("eabi") || triple.contains("unknown-unknown") { "baremetal".into() }
    else { "unknown".into() }
}

fn infer_arch(triple: &str) -> String {
    let first = triple.split('-').next().unwrap_or(triple);
    if first.starts_with("thumb") || first.starts_with("arm") && !first.starts_with("arm64") { "arm".into() }
    else if first == "aarch64" || first == "arm64" { "arm64".into() }
    else if first == "x86_64" || first == "amd64" { "x86_64".into() }
    else if first.starts_with("riscv32") { "riscv32".into() }
    else if first.starts_with("riscv64") { "riscv64".into() }
    else if first.starts_with("wasm32") { "wasm32".into() }
    else if first.starts_with("avr") { "avr".into() }
    else { first.into() }
}

fn infer_ptr_bits(arch: &str) -> u32 {
    match arch {
        "arm" | "riscv32" | "wasm32" | "x86" => 32,
        "avr" => 16,
        _ => 64,
    }
}

pub fn list_builtin_targets() -> Vec<TargetSummary> {
    let mut out = Vec::new();
    for &(name, cat, _) in BUILTIN_TARGETS {
        if cat == "embedded-base" {
            continue;
        }
        if let Ok(rt) = resolve_target(name) {
            out.push(TargetSummary {
                name: rt.name,
                llvm_target: rt.llvm_target,
                category: cat,
                freestanding: rt.freestanding,
                description: rt.description,
            });
        }
    }
    out
}

/// Zero-OS, zero-libc Freestanding Perceus Runtime for Bare-Metal MCUs
/// (ARM Cortex-M0/M4/M7, RP2040, STM32F4, RISC-V ESP32-C3, AVR, Wasm32 freestanding).
pub const TAUT_AOT_FREESTANDING_RT_C: &str = include_str!("../runtime/c/taut_freestanding_rt.c");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_all_builtin_targets_and_inheritance() {
        let all = list_builtin_targets();
        assert!(all.len() >= 20, "expected >= 20 built-in targets, got {}", all.len());

        let rp = resolve_target("rp2040").expect("resolve rp2040");
        assert_eq!(rp.llvm_target, "thumbv6m-none-eabi");
        assert_eq!(rp.cpu.as_deref(), Some("cortex-m0plus"));
        assert!(rp.freestanding);
        assert!(rp.build_tags.contains(&"cortexm".to_string()));
        assert!(rp.build_tags.contains(&"rp2040".to_string()));

        let esp = resolve_target("esp32c3").expect("resolve esp32c3");
        assert_eq!(esp.llvm_target, "riscv32-unknown-none-elf");
        assert!(esp.freestanding);
        assert!(esp.cflags.iter().any(|f| f.contains("rv32imc")));

        let lnx = resolve_target("linux-x86_64").expect("resolve linux-x86_64");
        assert_eq!(lnx.llvm_target, "x86_64-unknown-linux-gnu");
        assert!(!lnx.freestanding);

        let lnx_cu = resolve_target("linux-x86_64-cuda").expect("resolve linux-x86_64-cuda");
        assert_eq!(lnx_cu.llvm_target, "x86_64-unknown-linux-gnu");
        assert!(!lnx_cu.freestanding);
        assert!(lnx_cu.build_tags.contains(&"cuda".to_string()));
        assert!(lnx_cu.cflags.iter().any(|f| f.contains("TAUT_TARGET_CUDA")));

        for &(tname, os_exp, tag_exp) in &[
            ("windows-x86_64-cuda", "windows", "cuda"),
            ("linux-x86_64-rocm", "linux", "rocm"),
            ("windows-x86_64-rocm", "windows", "rocm"),
            ("linux-x86_64-vulkan", "linux", "vulkan"),
            ("windows-x86_64-vulkan", "windows", "vulkan"),
        ] {
            let t = resolve_target(tname).unwrap_or_else(|e| panic!("resolve {}: {}", tname, e));
            assert_eq!(t.os, os_exp);
            assert!(t.build_tags.contains(&tag_exp.to_string()));
        }

        let raw = resolve_target("aarch64-unknown-linux-musl").expect("resolve raw triple");
        assert_eq!(raw.os, "linux");
        assert_eq!(raw.arch, "arm64");
    }
}
