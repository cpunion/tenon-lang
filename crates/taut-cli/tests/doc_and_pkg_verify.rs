//! End-to-End Integration Tests for Contract-Aware `taut doc` and Fail-Closed `taut pkg verify`.

use std::fs;
use std::process::Command;

fn taut_bin() -> &'static str {
    env!("CARGO_BIN_EXE_taut")
}

#[test]
fn taut_doc_generates_html_markdown_contracts_and_c_abi_layout() {
    let dir = std::env::temp_dir().join(format!("taut_doc_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_path = dir.join("sample_api.taut");
    let out_dir = dir.join("docs_out");
    fs::write(
        &src_path,
        r#"import std.ffi

/// Strictly positive 64-bit integer.
pub type Positive = Int where self >= 1

/// C-ABI network packet header with verified alignment.
@ffi.repr(C)
pub record Packet {
    header UInt32
    payload Int64
}

/// Execution mode with optional tuning parameter.
pub enum Mode {
    Fast(Int)
    Idle
}

/// Divides `a` by strictly positive `b` with verified non-negative output.
pub pure fn safe_div(a Int, b Positive) Int
    requires a >= 0
    ensures result >= 0
{
    a / b
}
"#,
    )
    .unwrap();

    let out = Command::new(taut_bin())
        .args(["doc", src_path.to_str().unwrap(), "-o", out_dir.to_str().unwrap()])
        .output()
        .expect("run taut doc");
    assert!(
        out.status.success(),
        "taut doc failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let md = fs::read_to_string(out_dir.join("API.md")).expect("read API.md");
    let html = fs::read_to_string(out_dir.join("index.html")).expect("read index.html");
    let idx = fs::read_to_string(out_dir.join("search-index.json")).expect("read search-index.json");

    // Doc comments preserved
    assert!(md.contains("Strictly positive 64-bit integer."));
    assert!(html.contains("C-ABI network packet header"));
    assert!(md.contains("Divides `a` by strictly positive `b`"));

    // Formal contracts rendered in Markdown, HTML, and search index
    assert!(md.contains("where self >= 1"));
    assert!(md.contains("requires a >= 0"));
    assert!(md.contains("ensures result >= 0"));
    assert!(html.contains("Verified Contracts"));
    assert!(html.contains("requires a &gt;= 0"));
    assert!(idx.contains("\"safe_div\"") && idx.contains("ensures result >= 0"));

    // Payload enum variant rendered
    assert!(md.contains("Fast(Int) | Idle"));
    assert!(html.contains("Fast(Int) | Idle"));

    // @ffi.repr(C) byte layout computed & rendered (UInt32 @ 0 + 4B pad + Int64 @ 8 => size=16, align=8)
    assert!(md.contains("size = 16 B"), "missing C layout size in md:\n{md}");
    assert!(md.contains("align = 8 B"), "missing C layout align in md:\n{md}");
    assert!(md.contains("| `payload` | 8 | 8 | 8 |"), "missing field offset in md:\n{md}");
    assert!(html.contains("ABI Layout:") && html.contains("size = 16 B"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn taut_pkg_verify_passes_clean_and_fails_closed_on_tampering() {
    let dir = std::env::temp_dir().join(format!("taut_pkg_verify_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    fs::write(
        dir.join("taut.toml"),
        "[package]\nname = \"integrity_demo\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    let lib_path = dir.join("lib.taut");
    fs::write(&lib_path, "pub pure fn answer() Int { 42 }\n").unwrap();

    // 1. Generate deterministic SHA-256 lockfile
    let lock_out = Command::new(taut_bin())
        .args(["pkg", "lock", dir.to_str().unwrap()])
        .output()
        .expect("run taut pkg lock");
    assert!(
        lock_out.status.success(),
        "taut pkg lock failed: {}",
        String::from_utf8_lossy(&lock_out.stderr)
    );

    // 2. Clean package MUST pass `taut pkg verify`
    let ver_ok = Command::new(taut_bin())
        .args(["pkg", "verify", dir.to_str().unwrap()])
        .output()
        .expect("run taut pkg verify (clean)");
    assert!(
        ver_ok.status.success(),
        "clean taut pkg verify failed: {}",
        String::from_utf8_lossy(&ver_ok.stderr)
    );

    // 3. Tamper with 1 line of source -> `taut pkg verify` MUST fail closed with exact SHA-256 mismatch!
    fs::write(&lib_path, "pub pure fn answer() Int { 43 }\n").unwrap();
    let ver_bad = Command::new(taut_bin())
        .args(["pkg", "verify", dir.to_str().unwrap()])
        .output()
        .expect("run taut pkg verify (tampered)");
    assert!(
        !ver_bad.status.success(),
        "tampered package MUST fail closed on `taut pkg verify`!"
    );
    let stderr = String::from_utf8_lossy(&ver_bad.stderr);
    assert!(
        stderr.contains("SHA-256 mismatch for package `integrity_demo`"),
        "expected per-package SHA-256 mismatch diagnostic, got:\n{stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn taut_pkg_evolution_semver_gate_blocks_breaking_minor_and_allows_major_bump() {
    let base = std::env::temp_dir().join(format!("taut_pkg_evolve_gate_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let v1_dir = base.join("v1");
    let v2_minor_dir = base.join("v2_minor");
    let v2_major_dir = base.join("v2_major");
    fs::create_dir_all(&v1_dir).unwrap();
    fs::create_dir_all(&v2_minor_dir).unwrap();
    fs::create_dir_all(&v2_major_dir).unwrap();

    fs::write(
        v1_dir.join("taut.toml"),
        "[package]\nname = \"orders\"\nversion = \"1.0.0\"\n",
    )
    .unwrap();
    fs::write(
        v1_dir.join("schema.taut"),
        r#"import std.evolve

@evolve.schema(version = 1)
pub record Order {
    amount Int where self >= 0
}
"#,
    )
    .unwrap();

    // Breaking schema narrowing (amount >= 0 -> amount > 0) with only a minor bump (1.1.0) MUST fail closed!
    fs::write(
        v2_minor_dir.join("taut.toml"),
        "[package]\nname = \"orders\"\nversion = \"1.1.0\"\n",
    )
    .unwrap();
    fs::write(
        v2_minor_dir.join("schema.taut"),
        r#"import std.evolve

@evolve.schema(version = 2)
pub record Order {
    amount Int where self > 0
}
"#,
    )
    .unwrap();

    let bad = Command::new(taut_bin())
        .args([
            "pkg",
            "verify",
            v2_minor_dir.to_str().unwrap(),
            "--evolve-against",
            v1_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run taut pkg verify --evolve-against (minor breaking)");
    assert!(
        !bad.status.success(),
        "breaking schema change on minor bump MUST fail closed! stdout={}\nstderr={}",
        String::from_utf8_lossy(&bad.stdout),
        String::from_utf8_lossy(&bad.stderr)
    );
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        bad_err.contains("SemVer evolution gate blocked release"),
        "expected SemVer evolution gate diagnostic, got:\n{bad_err}"
    );

    // Same breaking schema change with a major SemVer bump (2.0.0) MUST be allowed!
    fs::write(
        v2_major_dir.join("taut.toml"),
        "[package]\nname = \"orders\"\nversion = \"2.0.0\"\n",
    )
    .unwrap();
    fs::write(
        v2_major_dir.join("schema.taut"),
        r#"import std.evolve

@evolve.schema(version = 2)
pub record Order {
    amount Int where self > 0
}
"#,
    )
    .unwrap();

    let ok = Command::new(taut_bin())
        .args([
            "pkg",
            "verify",
            v2_major_dir.to_str().unwrap(),
            "--evolve-against",
            v1_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run taut pkg verify --evolve-against (major bump)");
    assert!(
        ok.status.success(),
        "major SemVer bump should satisfy evolution gate: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    let _ = fs::remove_dir_all(&base);
}
