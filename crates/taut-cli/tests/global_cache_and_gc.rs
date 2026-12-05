//! End-to-end tests for the shared Go-style global cache directory and
//! two-tier (per-package version LRU + global access-LRU) async background GC.

use std::fs::{self, OpenOptions};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, SystemTime};

fn taut_bin() -> &'static str {
    env!("CARGO_BIN_EXE_taut")
}

/// Spawns `taut` with an isolated `TAUT_CACHE_DIR` and strips any CI-wide cache-disable env vars
/// (`TAUT_NO_CACHE`, `TAUT_NO_DISK_CACHE`, `TAUT_BUILD_CACHE_DIR`, `TAUT_CACHE_NO_AUTO_GC`).
fn taut_cmd(shared_cache: &Path) -> Command {
    let mut cmd = Command::new(taut_bin());
    cmd.env_remove("TAUT_NO_CACHE")
        .env_remove("TAUT_NO_DISK_CACHE")
        .env_remove("TAUT_BUILD_CACHE_DIR")
        .env_remove("TAUT_CACHE_NO_AUTO_GC")
        .env("TAUT_CACHE_DIR", shared_cache);
    cmd
}

fn list_files_recursive(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    fn walk(d: &Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = fs::read_dir(d) else { return };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
    walk(dir, &mut out);
    out
}

#[test]
fn taut_check_and_build_use_shared_cache_with_zero_local_dot_taut_cache() {
    let ws = std::env::temp_dir().join(format!("taut_shared_cache_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&ws);
    let proj = ws.join("proj");
    let shared_cache = ws.join("shared_cache");
    fs::create_dir_all(&proj).unwrap();

    let src_path = proj.join("hello.taut");
    fs::write(
        &src_path,
        r#"pub pure fn double(x Int) Int
    requires x >= 0 && x <= 1000
    ensures result == x + x
{
    x + x
}

pub fn main() Int {
    double(21)
}
"#,
    )
    .unwrap();

    // 1. `taut cache dir` prints our configured shared root
    let dir_out = taut_cmd(&shared_cache)
        .args(["cache", "dir"])
        .output()
        .expect("run taut cache dir");
    assert!(dir_out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&dir_out.stdout).trim(),
        shared_cache.to_string_lossy()
    );

    // 2. Run `taut check` + `taut build --opt O2` inside `proj`
    let chk = taut_cmd(&shared_cache)
        .args(["check", src_path.to_str().unwrap()])
        .current_dir(&proj)
        .env("TAUT_CACHE_NO_AUTO_GC", "1")
        .output()
        .expect("run taut check");
    assert!(
        chk.status.success(),
        "taut check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );

    let bin_out = proj.join("hello_bin");
    let bld = taut_cmd(&shared_cache)
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--opt",
            "O2",
            "-o",
            bin_out.to_str().unwrap(),
        ])
        .current_dir(&proj)
        .env("TAUT_CACHE_NO_AUTO_GC", "1")
        .output()
        .expect("run taut build");
    assert!(
        bld.status.success(),
        "taut build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );

    // Zero `.taut-cache` pollution inside the project directory!
    assert!(
        !proj.join(".taut-cache").exists(),
        "project directory must not contain local `.taut-cache`"
    );

    // Shared cache must contain build/ and verify/ bucketed artifacts
    let build_files = list_files_recursive(&shared_cache.join("build"));
    let verify_files = list_files_recursive(&shared_cache.join("verify"));
    assert!(
        !build_files.is_empty(),
        "expected cached build objects in {}",
        shared_cache.join("build").display()
    );
    assert!(
        !verify_files.is_empty(),
        "expected cached verify shards in {}",
        shared_cache.join("verify").display()
    );
    assert!(
        build_files
            .iter()
            .any(|p| p.file_name().and_then(|s| s.to_str()).unwrap_or("").contains("__")),
        "expected bucketed `<bucket>__<hash>` filenames in build cache: {:?}",
        build_files
    );

    // Second build must hit whole-build fastbin cache
    let bld2 = taut_cmd(&shared_cache)
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--opt",
            "O2",
            "-o",
            bin_out.to_str().unwrap(),
        ])
        .current_dir(&proj)
        .env("TAUT_CACHE_NO_AUTO_GC", "1")
        .output()
        .expect("run second taut build");
    assert!(bld2.status.success());
    let bld2_stdout = String::from_utf8_lossy(&bld2.stdout);
    assert!(
        bld2_stdout.contains("cache=1/1 obj") || bld2_stdout.contains("cache=2/2 obj") || bld2_stdout.contains("cache=3/3 obj"),
        "expected warm cache hit on 2nd build, got: {}",
        bld2_stdout
    );

    // `taut cache status` succeeds and reports the shared root
    let st = taut_cmd(&shared_cache)
        .args(["cache", "status"])
        .current_dir(&proj)
        .output()
        .expect("run taut cache status");
    assert!(st.status.success());
    let st_out = String::from_utf8_lossy(&st.stdout);
    assert!(st_out.contains("Shared Taut Cache Root:"), "status={}", st_out);
    assert!(st_out.contains("[build ]"), "status={}", st_out);

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn taut_async_background_gc_evicts_superseded_versions_while_preserving_unchanged_packages() {
    let ws = std::env::temp_dir().join(format!("taut_async_gc_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&ws);
    let proj = ws.join("proj");
    let shared_cache = ws.join("shared_cache");
    fs::create_dir_all(&proj).unwrap();

    // Multi-file package with a stable unchanged library module + an actively edited entry file
    let stable_lib = proj.join("stable_lib.taut");
    fs::write(
        &stable_lib,
        "pub pure fn base_val() Int { 100 }\n",
    )
    .unwrap();

    let app_path = proj.join("app.taut");
    let out_bin = proj.join("app_bin");

    // Perform 4 edits to `app.taut` with auto-GC paused so 4 superseded versions accumulate
    for v in 1..=4 {
        fs::write(
            &app_path,
            format!(
                "import stable_lib\npub fn main() Int {{ stable_lib.base_val() + {} }}\n",
                v
            ),
        )
        .unwrap();
        let res = taut_cmd(&shared_cache)
            .args([
                "build",
                app_path.to_str().unwrap(),
                "--opt",
                "O0",
                "-o",
                out_bin.to_str().unwrap(),
            ])
            .current_dir(&proj)
            .env("TAUT_CACHE_NO_AUTO_GC", "1")
            .output()
            .expect("build version");
        assert!(
            res.status.success(),
            "build v{} failed:\n{}",
            v,
            String::from_utf8_lossy(&res.stderr)
        );
        // Ensure distinct mtimes across versions
        std::thread::sleep(Duration::from_millis(25));
    }

    // Plant an aged stable package object (5 days old) in its own bucket to verify
    // that Tier-1 per-package version LRU NEVER evicts an unchanged stable package!
    let stable_marker = shared_cache
        .join("build")
        .join("unit_stable_pkg_aabbccdd_o0__0123456789abcdef01234567.o");
    fs::write(&stable_marker, vec![0x5Au8; 2048]).unwrap();
    let old_ts = SystemTime::now() - Duration::from_secs(5 * 86_400);
    OpenOptions::new()
        .write(true)
        .open(&stable_marker)
        .unwrap()
        .set_modified(old_ts)
        .unwrap();

    let count_fastbin_outs = || -> usize {
        list_files_recursive(&shared_cache.join("build"))
            .into_iter()
            .filter(|p| {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                n.starts_with("fastbin_v1_") && n.ends_with(".out")
            })
            .count()
    };
    assert_eq!(count_fastbin_outs(), 4, "expected 4 accumulated fastbin versions before GC");

    // 5th build enables async detached background GC with cooldown=0 & keep_versions=2
    fs::write(
        &app_path,
        "import stable_lib\npub fn main() Int { stable_lib.base_val() + 5 }\n",
    )
    .unwrap();
    let res5 = taut_cmd(&shared_cache)
        .args([
            "build",
            app_path.to_str().unwrap(),
            "--opt",
            "O0",
            "-o",
            out_bin.to_str().unwrap(),
        ])
        .current_dir(&proj)
        .env("TAUT_CACHE_GC_INTERVAL_SECS", "0")
        .env("TAUT_CACHE_KEEP_VERSIONS", "2")
        .env("TAUT_CACHE_GRACE_HOURS", "0")
        .output()
        .expect("build v5 with async GC");
    assert!(res5.status.success());

    // Wait briefly for the detached background `taut cache gc --background` child to finish
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        if count_fastbin_outs() <= 2 && !shared_cache.join(".gc.lock").exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    assert_eq!(
        count_fastbin_outs(),
        2,
        "detached async GC should keep latest 2 versions of `app` and evict the 3 older superseded ones"
    );
    assert!(
        stable_marker.exists(),
        "unchanged stable package (`stable_marker`, 5 days old) MUST survive per-package version LRU!"
    );
    assert!(
        !shared_cache.join(".gc.lock").exists(),
        ".gc.lock should be released after background GC exits"
    );
    assert!(
        shared_cache.join(".gc_stamp").exists(),
        ".gc_stamp cooldown marker should exist after GC"
    );

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn taut_multi_repo_different_generics_and_runtime_features_never_thrash() {
    let ws = std::env::temp_dir().join(format!("taut_multi_repo_antithrash_{}", std::process::id()));
    let _ = fs::remove_dir_all(&ws);
    let shared_cache = ws.join("shared_cache");

    // 3 separate repos sharing the SAME global cache, with distinct generic instantiations
    // of `std.collections.map` AND distinct runtime feature mixes (pure vs `std.os.io`)!
    let repo_a = ws.join("repo_a");
    let repo_b = ws.join("repo_b");
    let repo_c = ws.join("repo_c");
    for d in [&repo_a, &repo_b, &repo_c] {
        fs::create_dir_all(d).unwrap();
    }

    let src_a = repo_a.join("main.taut");
    fs::write(
        &src_a,
        r#"import std.collections.map
pub fn main() Int {
    var m = map.Map[Int, Int].new()
    m.set(1, 41)
    match m.get(1) {
        Some(v) => v
        None => 0
    }
}
"#,
    )
    .unwrap();

    let src_b = repo_b.join("main.taut");
    fs::write(
        &src_b,
        r#"import std.collections.map
import std.os.io
pub fn main() Int {
    var m = map.Map[Text, Int].new()
    m.set("k", 7)
    let v = match m.get("k") {
        Some(x) => x
        None => 0
    }
    if v < 0 { io.println("neg") }
    v
}
"#,
    )
    .unwrap();

    let src_c = repo_c.join("main.taut");
    fs::write(
        &src_c,
        r#"import std.collections.map
pub fn main() Int {
    var m = map.Map[Text, Text].new()
    m.set("a", "ok")
    match m.get("a") {
        Some(s) => if s == "ok" { 1 } else { 0 }
        None => 0
    }
}
"#,
    )
    .unwrap();

    let bin_a = repo_a.join("bin_a");
    let bin_b = repo_b.join("bin_b");
    let bin_c = repo_c.join("bin_c");

    // 1. Cold build all 3 repos into the same shared global cache
    for (repo, src, bin) in [
        (&repo_a, &src_a, &bin_a),
        (&repo_b, &src_b, &bin_b),
        (&repo_c, &src_c, &bin_c),
    ] {
        let out = taut_cmd(&shared_cache)
            .args(["build", src.to_str().unwrap(), "--opt", "O0", "-o", bin.to_str().unwrap()])
            .current_dir(repo)
            .env("TAUT_CACHE_NO_AUTO_GC", "1")
            .output()
            .expect("cold build repo");
        assert!(
            out.status.success(),
            "build failed for {}:\n{}",
            src.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let count_matching = |prefix: &str, suffix: &str| -> usize {
        list_files_recursive(&shared_cache.join("build"))
            .into_iter()
            .filter(|p| {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                n.starts_with(prefix) && n.ends_with(suffix)
            })
            .count()
    };
    let rt_before = count_matching("rt_f", ".o");
    let units_before = count_matching("unit_", ".o");
    assert!(
        rt_before >= 2,
        "expected >= 2 distinct runtime feature buckets (pure vs os.io), got {}",
        rt_before
    );
    assert!(
        units_before >= 3,
        "expected >= 3 distinct monomorphized unit buckets across 3 repos, got {}",
        units_before
    );

    // 2. Run AGGRESSIVE GC (`--keep-versions 1 --burst-keep 1 --grace-hours 0`)!
    //    Because each repo has distinct `rt_f<mask>` + distinct monomorphized `unit_<pkg>_<sym_tag>`
    //    buckets, ZERO of the 3 repos' active objects should be evicted!
    let gc = taut_cmd(&shared_cache)
        .args(["cache", "gc", "--keep-versions", "1", "--burst-keep", "1", "--grace-hours", "0"])
        .output()
        .expect("run aggressive gc");
    assert!(gc.status.success(), "gc stderr: {}", String::from_utf8_lossy(&gc.stderr));

    assert_eq!(
        count_matching("rt_f", ".o"),
        rt_before,
        "distinct runtime feature buckets must NOT evict each other"
    );
    assert_eq!(
        count_matching("unit_", ".o"),
        units_before,
        "distinct monomorphized generic unit buckets across repos must NOT evict each other"
    );

    // 3. Rebuilding ALL 3 repos must STILL hit 100% cache (0 recompiled objects)!
    for (repo, src, bin) in [
        (&repo_a, &src_a, &bin_a),
        (&repo_b, &src_b, &bin_b),
        (&repo_c, &src_c, &bin_c),
    ] {
        let out = taut_cmd(&shared_cache)
            .args(["build", src.to_str().unwrap(), "--opt", "O0", "-o", bin.to_str().unwrap()])
            .current_dir(repo)
            .env("TAUT_CACHE_NO_AUTO_GC", "1")
            .output()
            .expect("warm rebuild repo");
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        // `cache=N/N obj` means 0 objects recompiled!
        let cache_part = stdout
            .split("cache=")
            .nth(1)
            .and_then(|s| s.split(" obj").next())
            .unwrap_or("");
        let mut nums = cache_part.split('/');
        let hit: usize = nums.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let tot: usize = nums.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        assert!(
            hit > 0 && hit == tot,
            "expected 100% cache hit after aggressive GC for {}, got: {}",
            src.display(),
            stdout
        );
    }

    let _ = fs::remove_dir_all(&ws);
}
