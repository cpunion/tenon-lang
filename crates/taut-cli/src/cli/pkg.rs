use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn default_registry_dir() -> PathBuf {
    if let Ok(r) = std::env::var("TAUT_REGISTRY") {
        return PathBuf::from(r);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".taut").join("registry")
}

fn fnv_hex_dir(dir: &Path) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    let mut stack = vec![dir.to_path_buf()];
    let mut files = Vec::new();
    while let Some(d) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&d) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    if p.file_name().and_then(|n| n.to_str()) != Some(".git") {
                        stack.push(p);
                    }
                } else if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "taut" || e == "toml") {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    for f in files {
        if let Ok(bytes) = fs::read(&f) {
            for &b in &bytes {
                h1 ^= b as u64;
                h1 = h1.wrapping_mul(0x100000001b3);
                h2 = h2.wrapping_mul(0xbf58476d1ce4e5b9) ^ (b as u64);
            }
        }
    }
    format!("{:016x}{:016x}", h1, h2)
}

fn copy_pkg_tree(src: &Path, dst: &Path) -> io::Result<()> {
    fs::create_dir_all(dst)?;
    for ent in fs::read_dir(src)? {
        let ent = ent?;
        let p = ent.path();
        let name = ent.file_name();
        if name == ".git" || name == "target" || name == ".taut-cache" {
            continue;
        }
        let target = dst.join(name);
        if p.is_dir() {
            copy_pkg_tree(&p, &target)?;
        } else {
            fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

pub(crate) fn cmd_cache(args: &[String]) -> ExitCode {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("status");
    let custom_dir = args
        .windows(2)
        .find(|w| w[0] == "--dir")
        .map(|w| PathBuf::from(&w[1]));
    let root = custom_dir
        .clone()
        .unwrap_or_else(taut_syntax::cache::cache_root);
    let background = args.iter().any(|a| a == "--background");

    match sub {
        "dir" | "path" => {
            println!("{}", root.display());
            ExitCode::SUCCESS
        }
        "status" | "info" => {
            println!("Shared Taut Cache Root: {}", root.display());
            let mut total_files = 0usize;
            let mut total_bytes = 0u64;
            if custom_dir.is_some() {
                let (f, b) = taut_syntax::cache::cache_tree_stats(&root);
                total_files += f;
                total_bytes += b;
                println!(
                    "  {:<48} {:>6} files  {:>10.1} KiB",
                    root.display(),
                    f,
                    b as f64 / 1024.0
                );
            } else {
                let buckets = [
                    ("build", taut_syntax::cache::build_cache_dir()),
                    ("verify", taut_syntax::cache::verify_cache_dir()),
                    ("smt", taut_syntax::cache::smt_cache_dir()),
                    ("gpu", taut_syntax::cache::gpu_cache_dir()),
                ];
                for (label, dir) in &buckets {
                    let (f, b) = taut_syntax::cache::cache_tree_stats(dir);
                    total_files += f;
                    total_bytes += b;
                    println!(
                        "  [{:<6}] {:<42} {:>6} files  {:>10.1} KiB",
                        label,
                        dir.display(),
                        f,
                        b as f64 / 1024.0
                    );
                }
                let legacy = PathBuf::from(".taut-cache");
                if legacy.is_dir() {
                    let (lf, lb) = taut_syntax::cache::cache_tree_stats(&legacy);
                    if lf > 0 {
                        println!(
                            "  [legacy] {:<42} {:>6} files  {:>10.1} KiB  (run `taut cache clean` to remove)",
                            legacy.display(),
                            lf,
                            lb as f64 / 1024.0
                        );
                    }
                }
            }
            let bg_pol = taut_syntax::cache::GcPolicy::from_env_background();
            println!(
                "Total shared cache: {} files, {:.2} MiB  (auto-GC policy: budget={} MiB -> {}%, keep={}/pkg [burst={}, grace={}h], max-age={}d)",
                total_files,
                total_bytes as f64 / (1024.0 * 1024.0),
                bg_pol.max_bytes / (1024 * 1024),
                bg_pol.low_watermark_pct,
                bg_pol
                    .keep_versions_per_bucket
                    .unwrap_or(taut_syntax::cache::DEFAULT_KEEP_VERSIONS_PER_BUCKET),
                bg_pol
                    .burst_keep_versions
                    .unwrap_or(taut_syntax::cache::DEFAULT_BURST_KEEP_VERSIONS),
                bg_pol.active_grace_age.as_secs() / 3600,
                bg_pol
                    .max_age
                    .map(|d| d.as_secs() / 86_400)
                    .unwrap_or(0)
            );
            ExitCode::SUCCESS
        }
        "gc" | "clean" => {
            let clean_all = args.iter().any(|a| a == "--all") || sub == "clean";
            let mut policy = if background {
                taut_syntax::cache::GcPolicy::from_env_background()
            } else if clean_all {
                taut_syntax::cache::GcPolicy::manual_budget(0, Some(0))
            } else {
                let mut pol = taut_syntax::cache::GcPolicy::from_env_background();
                pol.orphan_tmp_min_age = std::time::Duration::ZERO;
                pol
            };
            if let Some(mb) = args
                .windows(2)
                .find(|w| w[0] == "--max-mb")
                .and_then(|w| w[1].parse::<u64>().ok())
            {
                policy.max_bytes = mb.saturating_mul(1024 * 1024);
                if !background {
                    policy.low_watermark_pct = 100;
                }
            }
            if let Some(k) = args
                .windows(2)
                .find(|w| w[0] == "--keep-versions")
                .and_then(|w| w[1].parse::<usize>().ok())
            {
                policy.keep_versions_per_bucket = if k == 0 { None } else { Some(k) };
                if let Some(bk) = policy.burst_keep_versions {
                    policy.burst_keep_versions = Some(bk.max(k));
                }
            }
            if let Some(bk) = args
                .windows(2)
                .find(|w| w[0] == "--burst-keep")
                .and_then(|w| w[1].parse::<usize>().ok())
            {
                policy.burst_keep_versions = Some(bk);
            }
            if let Some(h) = args
                .windows(2)
                .find(|w| w[0] == "--grace-hours")
                .and_then(|w| w[1].parse::<u64>().ok())
            {
                policy.active_grace_age = std::time::Duration::from_secs(h.saturating_mul(3600));
            }
            if let Some(days) = args
                .windows(2)
                .find(|w| w[0] == "--max-age-days")
                .and_then(|w| w[1].parse::<u64>().ok())
            {
                policy.max_age = if days == 0 {
                    None
                } else {
                    Some(std::time::Duration::from_secs(days.saturating_mul(86_400)))
                };
            }

            if background {
                let _ = taut_syntax::cache::run_locked_gc(&root, &policy);
                return ExitCode::SUCCESS;
            }

            let mut total_removed = 0usize;
            let mut total_freed = 0u64;
            let mut superseded = 0usize;
            let mut expired = 0usize;
            let mut lru = 0usize;
            let mut remaining_bytes = 0u64;

            match taut_syntax::cache::run_locked_gc(&root, &policy) {
                Ok(Some(st)) => {
                    total_removed += st.removed_files;
                    total_freed += st.freed_bytes;
                    superseded += st.superseded_removed;
                    expired += st.expired_removed;
                    lru += st.lru_removed;
                    remaining_bytes += st.remaining_bytes;
                }
                Ok(None) => {
                    println!("Cache GC skipped: another GC worker already holds `{}`", root.join(".gc.lock").display());
                    return ExitCode::SUCCESS;
                }
                Err(e) => {
                    eprintln!("warning: failed to prune `{}`: {}", root.display(), e);
                }
            }

            if custom_dir.is_none() {
                let legacy = PathBuf::from(".taut-cache");
                if legacy.is_dir() {
                    if clean_all {
                        let (lf, lb) = taut_syntax::cache::cache_tree_stats(&legacy);
                        if fs::remove_dir_all(&legacy).is_ok() {
                            total_removed += lf;
                            total_freed += lb;
                        }
                    } else if let Ok(st) = taut_syntax::cache::prune_cache_tree(&legacy, &policy) {
                        total_removed += st.removed_files;
                        total_freed += st.freed_bytes;
                        superseded += st.superseded_removed;
                        expired += st.expired_removed;
                        lru += st.lru_removed;
                        remaining_bytes += st.remaining_bytes;
                    }
                }
            }

            println!(
                "Cache GC complete (budget={} MiB, keep={}/pkg): removed {} file(s) [superseded={}, expired={}, lru={}], freed {:.1} KiB, remaining {:.2} MiB",
                policy.max_bytes / (1024 * 1024),
                policy.keep_versions_per_bucket.unwrap_or(0),
                total_removed,
                superseded,
                expired,
                lru,
                total_freed as f64 / 1024.0,
                remaining_bytes as f64 / (1024.0 * 1024.0)
            );
            ExitCode::SUCCESS
        }
        other => {
            eprintln!(
                "unknown `taut cache` subcommand `{}` (expected dir|status|gc|clean)",
                other
            );
            ExitCode::from(2)
        }
    }
}

fn parse_semver_major(ver: &str) -> Option<u64> {
    ver.trim()
        .trim_start_matches('v')
        .split('.')
        .next()
        .and_then(|s| s.parse::<u64>().ok())
}

fn collect_taut_sources_rel(root: &Path) -> std::collections::BTreeMap<String, PathBuf> {
    let mut out = std::collections::BTreeMap::new();
    fn walk(base: &Path, dir: &Path, out: &mut std::collections::BTreeMap<String, PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for ent in rd.flatten() {
            let p = ent.path();
            let name = ent.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || name == "target" || name == "vendor" {
                continue;
            }
            if p.is_dir() {
                walk(base, &p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("taut")
                && !name.ends_with("_test.taut")
            {
                if let Ok(rel) = p.strip_prefix(base) {
                    out.insert(rel.to_string_lossy().to_string(), p);
                }
            }
        }
    }
    walk(root, root, &mut out);
    out
}

/// M4 Package Evolution Gate: runs `taut_evolve::check_evolution` across matching `.taut` modules
/// between `prev_dir` and `cur_dir`, blocking breaking schema changes unless SemVer major bumped.
fn check_pkg_evolution_semver_gate(
    prev_dir: &Path,
    cur_dir: &Path,
    cur_ver: &str,
) -> Result<String, String> {
    let prev_ver = taut_syntax::TautManifest::load_from_dir(prev_dir)
        .ok()
        .flatten()
        .map(|m| m.version)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "0.1.0".into());
    let prev_major = parse_semver_major(&prev_ver).unwrap_or(0);
    let cur_major = parse_semver_major(cur_ver).unwrap_or(0);
    let is_major_bump = cur_major > prev_major;

    let prev_files = collect_taut_sources_rel(prev_dir);
    let cur_files = collect_taut_sources_rel(cur_dir);
    let mut checked_files = 0usize;
    let mut breaking_notes = Vec::new();

    for (rel, prev_path) in &prev_files {
        let Some(cur_path) = cur_files.get(rel) else {
            continue;
        };
        let prev_src = fs::read_to_string(prev_path)
            .map_err(|e| format!("failed to read `{}`: {}", prev_path.display(), e))?;
        let cur_src = fs::read_to_string(cur_path)
            .map_err(|e| format!("failed to read `{}`: {}", cur_path.display(), e))?;
        if !prev_src.contains("evolve.schema") && !cur_src.contains("evolve.schema") {
            continue;
        }
        let p1 = super::common::load_and_parse(&prev_path.to_string_lossy())
            .map_err(|e| format!("evolution baseline `{}` parse failed: {}", prev_path.display(), e))?;
        let p2 = super::common::load_and_parse(&cur_path.to_string_lossy())
            .map_err(|e| format!("evolution target `{}` parse failed: {}", cur_path.display(), e))?;
        let rep = taut_evolve::check_evolution(&p1, &p2);
        checked_files += 1;
        if !rep.safe_to_release {
            let details: Vec<String> = rep
                .entities
                .iter()
                .map(|ent| format!("{} ({:?})", ent.record_name, ent.verdict))
                .collect();
            breaking_notes.push(format!("{}: {}", rel, details.join(", ")));
        }
    }

    if !breaking_notes.is_empty() && !is_major_bump {
        return Err(format!(
            "SemVer evolution gate blocked release `v{}` -> `v{}`: breaking `@evolve.schema` change detected without major version bump ({}); add a verified `@evolve.migration` lens or bump major version to `{}.0.0`",
            prev_ver,
            cur_ver,
            breaking_notes.join("; "),
            prev_major + 1
        ));
    }

    Ok(format!(
        "evolution gate verified {} schema module(s) (`v{}` -> `v{}`, major_bump={})",
        checked_files, prev_ver, cur_ver, is_major_bump
    ))
}

pub(crate) fn cmd_pkg(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("usage: taut pkg <init|lock|verify|tree|update|audit|export-repo|add|sync|vendor|publish|search|login|logout|serve|check> [dir] [--workspace]");
        return ExitCode::from(2);
    }
    match args[0].as_str() {
        "init" => {
            let dir = PathBuf::from(args.get(1).filter(|a| !a.starts_with('-')).map(|s| s.as_str()).unwrap_or("."));
            let _ = fs::create_dir_all(&dir);
            let name = args
                .windows(2)
                .find(|w| w[0] == "--name")
                .map(|w| w[1].clone())
                .unwrap_or_else(|| {
                    dir.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("taut_pkg")
                        .to_string()
                });
            let toml = dir.join("taut.toml");
            if !toml.exists() {
                let _ = fs::write(&toml, format!("[package]\nname = \"{}\"\nversion = \"0.1.0\"\n", name));
            }
            let lib = dir.join("lib.taut");
            if !lib.exists() {
                let _ = fs::write(&lib, "@ffi.export\npub fn pkg_version() Int { 1 }\n");
            }
            println!("Initialized Taut package `{}` in `{}`", name, dir.display());
            ExitCode::SUCCESS
        }
        "publish" => {
            let dir = PathBuf::from(args.get(1).filter(|a| !a.starts_with('-')).map(|s| s.as_str()).unwrap_or("."));
            let allow_private = args.iter().any(|a| a == "--allow-private");
            let prev_dir = args
                .windows(2)
                .find(|w| w[0] == "--prev")
                .map(|w| PathBuf::from(&w[1]));
            let reg_arg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            let Ok(Some(manifest)) = taut_syntax::TautManifest::load_from_dir(&dir) else {
                eprintln!("error: missing `{}`", dir.join("taut.toml").display());
                return ExitCode::from(1);
            };
            let pkg_name = manifest.name.clone();
            let pkg_ver = if manifest.version.is_empty() {
                "0.1.0".to_string()
            } else {
                manifest.version.clone()
            };
            if let Some(ref pdir) = prev_dir {
                if let Err(msg) = check_pkg_evolution_semver_gate(pdir, &dir, &pkg_ver) {
                    eprintln!("error: {}", msg);
                    return ExitCode::from(1);
                }
            }
            if pkg_name.is_empty() {
                eprintln!("error: `taut.toml` missing package `name`");
                return ExitCode::from(1);
            }
            let raw_reg = reg_arg
                .clone()
                .or_else(|| env::var("TAUT_REGISTRY").ok().filter(|s| !s.trim().is_empty()))
                .unwrap_or_else(|| default_registry_dir().to_string_lossy().to_string());
            let reg_allowed = !manifest.publish_registries.is_empty()
                && reg_arg
                    .as_deref()
                    .is_some_and(|r| manifest.publish_registries.iter().any(|a| a == r));
            if manifest.private && !reg_allowed && !allow_private {
                eprintln!(
                    "error: package `{}` is marked `private = true` / `publish = false` (add registry to `publish_registries` or pass `--allow-private`)",
                    pkg_name
                );
                return ExitCode::from(1);
            }
            let (resolved_reg, auth_env) = manifest.resolve_registry(&raw_reg);
            let reg_spec = resolved_reg.to_string();
            if reg_spec.starts_with("http://") || reg_spec.starts_with("https://") {
                let (digest, bundle_json) = match taut_syntax::pack_package_json(&dir, &pkg_name, &pkg_ver) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("error: failed to pack package: {}", e);
                        return ExitCode::from(1);
                    }
                };
                let base = reg_spec.trim_end_matches('/');
                let put_url = format!("{}/packages/{}/{}", base, pkg_name, pkg_ver);
                let token = taut_syntax::resolve_auth_token(base, auth_env, false);
                match taut_syntax::http_request_with_auth(
                    "PUT",
                    &put_url,
                    Some(bundle_json.as_bytes()),
                    Some("application/json"),
                    token.as_deref(),
                ) {
                    Ok((code, body)) if (200..300).contains(&code) => {
                        println!(
                            "Published `{}@{}` (sha256={}) -> `{}`",
                            pkg_name,
                            pkg_ver,
                            &digest[..16.min(digest.len())],
                            put_url
                        );
                        let _ = body;
                        ExitCode::SUCCESS
                    }
                    Ok((code, body)) => {
                        eprintln!(
                            "error: HTTP registry rejected publish ({}): {}",
                            code,
                            String::from_utf8_lossy(&body)
                        );
                        ExitCode::from(1)
                    }
                    Err(e) => {
                        eprintln!("error: HTTP publish failed: {}", e);
                        ExitCode::from(1)
                    }
                }
            } else {
                let reg = PathBuf::from(&reg_spec);
                let digest = taut_syntax::hash_package_dir(&dir)
                    .unwrap_or_else(|_| fnv_hex_dir(&dir));
                let pkg_dst = reg.join("packages").join(&pkg_name).join(&pkg_ver);
                if let Err(e) = copy_pkg_tree(&dir, &pkg_dst) {
                    eprintln!("error: failed to publish package files: {}", e);
                    return ExitCode::from(1);
                }
                let idx_path = reg.join("index.json");
                let mut entries: Vec<serde_json::Value> = fs::read_to_string(&idx_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or_default();
                entries.retain(|e| {
                    !(e.get("name").and_then(|v| v.as_str()) == Some(pkg_name.as_str())
                        && e.get("version").and_then(|v| v.as_str()) == Some(pkg_ver.as_str()))
                });
                entries.push(serde_json::json!({
                    "name": pkg_name,
                    "version": pkg_ver,
                    "digest": digest,
                    "path": pkg_dst.display().to_string(),
                }));
                let _ = fs::create_dir_all(&reg);
                let _ = fs::write(&idx_path, serde_json::to_string_pretty(&entries).unwrap());
                println!(
                    "Published `{}@{}` (digest={}) -> `{}`",
                    pkg_name,
                    pkg_ver,
                    &digest[..16.min(digest.len())],
                    pkg_dst.display()
                );
                ExitCode::SUCCESS
            }
        }
        "search" => {
            let query = args
                .get(1)
                .filter(|a| !a.starts_with('-'))
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            let reg_spec = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone())
                .or_else(|| env::var("TAUT_REGISTRY").ok().filter(|s| !s.trim().is_empty()))
                .unwrap_or_else(|| default_registry_dir().to_string_lossy().to_string());
            let entries: Vec<serde_json::Value> = if reg_spec.starts_with("http://") || reg_spec.starts_with("https://") {
                let base = reg_spec.trim_end_matches('/');
                let idx_url = format!("{}/index.json", base);
                let token = taut_syntax::resolve_auth_token(base, None, false);
                match taut_syntax::http_request_with_auth("GET", &idx_url, None, None, token.as_deref()) {
                    Ok((200, body)) => serde_json::from_slice(&body).unwrap_or_default(),
                    Ok((code, _)) => {
                        eprintln!("error: HTTP registry `{}` returned status {}", idx_url, code);
                        return ExitCode::from(1);
                    }
                    Err(e) => {
                        eprintln!("error: failed to query HTTP registry `{}`: {}", idx_url, e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                let idx_path = PathBuf::from(&reg_spec).join("index.json");
                fs::read_to_string(&idx_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or_default()
            };
            let mut found = 0usize;
            for e in entries {
                let nm = e.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let ver = e.get("version").and_then(|v| v.as_str()).unwrap_or("");
                let dig = e.get("digest").and_then(|v| v.as_str()).unwrap_or("");
                let pth = e
                    .get("path")
                    .or_else(|| e.get("url"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if query.is_empty() || nm.to_ascii_lowercase().contains(&query) {
                    println!("  {:<24} {:<10} digest={}  src={}", nm, ver, &dig[..dig.len().min(16)], pth);
                    found += 1;
                }
            }
            if found == 0 {
                println!("No packages matching `{}` in registry `{}`.", query, reg_spec);
            }
            ExitCode::SUCCESS
        }
        "login" => {
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry" || w[0] == "--host")
                .map(|w| w[1].clone())
                .or_else(|| args.get(1).filter(|a| !a.starts_with('-')).cloned());
            let tok = args
                .windows(2)
                .find(|w| w[0] == "--token")
                .map(|w| w[1].clone())
                .or_else(|| env::var("TAUT_REGISTRY_TOKEN").ok());
            let (Some(scope), Some(token)) = (reg, tok) else {
                eprintln!("usage: taut pkg login --registry <url-or-host> --token <token>");
                return ExitCode::from(2);
            };
            match taut_syntax::save_credential(&scope, &token) {
                Ok(p) => {
                    println!("Saved credential for `{}` -> `{}` (mode 0600)", scope, p.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "logout" => {
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry" || w[0] == "--host")
                .map(|w| w[1].clone())
                .or_else(|| args.get(1).filter(|a| !a.starts_with('-')).cloned());
            let Some(scope) = reg else {
                eprintln!("usage: taut pkg logout --registry <url-or-host>");
                return ExitCode::from(2);
            };
            match taut_syntax::remove_credential(&scope) {
                Ok(true) => {
                    println!("Removed credential for `{}`", scope);
                    ExitCode::SUCCESS
                }
                Ok(false) => {
                    println!("No stored credential found for `{}`", scope);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "serve" => {
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| PathBuf::from(&w[1]))
                .unwrap_or_else(default_registry_dir);
            let addr = args
                .windows(2)
                .find(|w| w[0] == "--addr")
                .map(|w| w[1].clone())
                .unwrap_or_else(|| "127.0.0.1:8787".to_string());
            let required_token = args
                .windows(2)
                .find(|w| w[0] == "--token")
                .map(|w| w[1].clone())
                .or_else(|| env::var("TAUT_REGISTRY_SERVER_TOKEN").ok().filter(|s| !s.trim().is_empty()));
            let _ = fs::create_dir_all(&reg);
            let listener = match std::net::TcpListener::bind(&addr) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("error: failed to bind registry server on `{}`: {}", addr, e);
                    return ExitCode::from(1);
                }
            };
            println!(
                "Taut HTTP Package Registry serving `{}` on http://{}{}",
                reg.display(),
                listener.local_addr().map(|a| a.to_string()).unwrap_or(addr),
                if required_token.is_some() { " (Bearer auth enabled)" } else { "" }
            );
            for stream in listener.incoming().flatten() {
                handle_registry_http_conn(stream, &reg, required_token.as_deref());
            }
            ExitCode::SUCCESS
        }
        "lock" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                match taut_syntax::generate_lockfile(&tdir) {
                    Ok((content, count)) => {
                        let lock_path = tdir.join("taut.lock");
                        if let Err(e) = fs::write(&lock_path, content) {
                            eprintln!("failed to write `{}`: {}", lock_path.display(), e);
                            return ExitCode::from(1);
                        }
                        println!("Locked {} package(s) -> `{}`", count, lock_path.display());
                    }
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "verify" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let evolve_against = args
                .windows(2)
                .find(|w| w[0] == "--evolve-against")
                .map(|w| PathBuf::from(&w[1]));
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            if let Some(ref pdir) = evolve_against {
                let cur_ver = taut_syntax::TautManifest::load_from_dir(&dir)
                    .ok()
                    .flatten()
                    .map(|m| m.version)
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| "0.1.0".into());
                match check_pkg_evolution_semver_gate(pdir, &dir, &cur_ver) {
                    Ok(summary) => {
                        println!("PASS: {}", summary);
                    }
                    Err(msg) => {
                        eprintln!("error: {}", msg);
                        return ExitCode::from(1);
                    }
                }
                if !dir.join("taut.lock").is_file() {
                    return ExitCode::SUCCESS;
                }
            }
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            let mut failed = false;
            for tdir in targets {
                match taut_syntax::verify_lockfile(&tdir) {
                    Ok(count) => {
                        println!(
                            "PASS: verified {} locked package(s) SHA-256 integrity in `{}`",
                            count,
                            tdir.display()
                        );
                    }
                    Err(e) => {
                        eprintln!("{}", e);
                        failed = true;
                    }
                }
            }
            if failed {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        "tree" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                match taut_syntax::format_dep_tree(&tdir) {
                    Ok(tree) => print!("{}", tree),
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "update" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                let synced = match taut_syntax::sync_dependencies_with_options(
                    &tdir,
                    reg.as_deref(),
                    false,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                };
                match taut_syntax::generate_lockfile(&tdir) {
                    Ok((content, count)) => {
                        let lock_path = tdir.join("taut.lock");
                        if let Err(e) = fs::write(&lock_path, content) {
                            eprintln!("failed to write `{}`: {}", lock_path.display(), e);
                            return ExitCode::from(1);
                        }
                        println!(
                            "Updated {} dependency(ies) and locked {} package(s) -> `{}`",
                            synced.len(),
                            count,
                            lock_path.display()
                        );
                    }
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "audit" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let json_mode = args.iter().any(|a| a == "--json");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            let mut all_ok = true;
            let mut json_reports = Vec::new();
            for tdir in targets {
                match taut_syntax::audit_package(&tdir) {
                    Ok(rep) => {
                        if !rep.ok {
                            all_ok = false;
                        }
                        if json_mode {
                            json_reports.push(serde_json::json!({
                                "package": rep.package,
                                "version": rep.version,
                                "ok": rep.ok,
                                "dep_count": rep.dep_count,
                                "locked_count": rep.locked_count,
                                "warnings": rep.warnings,
                                "errors": rep.errors,
                            }));
                        } else {
                            let status = if rep.ok { "PASS" } else { "FAIL" };
                            println!(
                                "{}: {} v{} (deps={}, locked={}, warnings={}, errors={})",
                                status,
                                rep.package,
                                rep.version,
                                rep.dep_count,
                                rep.locked_count,
                                rep.warnings.len(),
                                rep.errors.len()
                            );
                            for w in &rep.warnings {
                                println!("  warn: {}", w);
                            }
                            for e in &rep.errors {
                                eprintln!("  error: {}", e);
                            }
                        }
                    }
                    Err(e) => {
                        all_ok = false;
                        if json_mode {
                            json_reports.push(serde_json::json!({
                                "package": tdir.display().to_string(),
                                "ok": false,
                                "errors": [e],
                            }));
                        } else {
                            eprintln!("FAIL: `{}`: {}", tdir.display(), e);
                        }
                    }
                }
            }
            if json_mode {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": all_ok,
                        "packages": json_reports,
                    }))
                    .unwrap_or_default()
                );
            }
            if all_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        "export-repo" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let out_base = args
                .windows(2)
                .find(|w| w[0] == "--out" || w[0] == "-o")
                .map(|w| PathBuf::from(&w[1]));
            let Some(out_root) = out_base else {
                eprintln!("usage: taut pkg export-repo [dir] [--workspace] --out <dest_dir>");
                return ExitCode::from(2);
            };
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                let dest = if workspace_mode {
                    let sub = tdir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("package");
                    out_root.join(sub)
                } else {
                    out_root.clone()
                };
                match taut_syntax::export_standalone_package_repo(&tdir, &dest) {
                    Ok((pkg_name, locked, digest)) => {
                        println!(
                            "Exported standalone repo `{}` (locked={}, sha256={}) -> `{}`",
                            pkg_name,
                            locked,
                            &digest[..16.min(digest.len())],
                            dest.display()
                        );
                    }
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "add" => {
            if args.len() < 2 {
                eprintln!("usage: taut pkg add <name> [--path <dir>] [--git <url> [--rev <r>]] [--version <v>] [--registry <url>] [--dir <pkg_dir>]");
                return ExitCode::from(2);
            }
            let dep_name = &args[1];
            let mut dep_path = String::new();
            let mut dep_git: Option<String> = None;
            let mut dep_rev: Option<String> = None;
            let mut dep_ver: Option<String> = None;
            let mut dep_reg: Option<String> = None;
            let mut pkg_dir = PathBuf::from(".");
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--path" if i + 1 < args.len() => {
                        dep_path = args[i + 1].clone();
                        i += 2;
                    }
                    "--git" if i + 1 < args.len() => {
                        dep_git = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--rev" if i + 1 < args.len() => {
                        dep_rev = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--version" if i + 1 < args.len() => {
                        dep_ver = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--registry" if i + 1 < args.len() => {
                        dep_reg = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--dir" if i + 1 < args.len() => {
                        pkg_dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let toml_path = pkg_dir.join("taut.toml");
            let mut existing = fs::read_to_string(&toml_path).unwrap_or_default();
            let mut block = format!("\n[dependencies.{}]\n", dep_name);
            if !dep_path.is_empty() {
                block.push_str(&format!("path = \"{}\"\n", dep_path));
            }
            if let Some(g) = dep_git {
                block.push_str(&format!("git = \"{}\"\n", g));
            }
            if let Some(r) = dep_rev {
                block.push_str(&format!("rev = \"{}\"\n", r));
            }
            if let Some(v) = dep_ver {
                block.push_str(&format!("version = \"{}\"\n", v));
            }
            if let Some(reg) = dep_reg {
                block.push_str(&format!("registry = \"{}\"\n", reg));
            }
            existing.push_str(&block);
            if let Err(e) = fs::write(&toml_path, existing) {
                eprintln!("failed to update `{}`: {}", toml_path.display(), e);
                return ExitCode::from(1);
            }
            println!("Added dependency `{}` to `{}`", dep_name, toml_path.display());
            ExitCode::SUCCESS
        }
        "sync" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            let offline = args.iter().any(|a| a == "--offline");
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                match taut_syntax::sync_dependencies_with_options(&tdir, reg.as_deref(), offline) {
                    Ok(synced) => {
                        println!(
                            "Synced {} dependency(ies) in `{}`{}",
                            synced.len(),
                            tdir.display(),
                            if offline { " (offline)" } else { "" }
                        );
                        for (name, p) in synced {
                            println!("  {} -> {}", name, p.display());
                        }
                    }
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "vendor" => {
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            match taut_syntax::vendor_dependencies(&dir, reg.as_deref()) {
                Ok(vendored) => {
                    println!("Vendored {} dependency(ies) into `{}`", vendored.len(), dir.join(".taut/deps").display());
                    for (name, p) in vendored {
                        println!("  {} -> {}", name, p.display());
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "check" | "info" => {
            let dir = PathBuf::from(args.get(1).map(|s| s.as_str()).unwrap_or("."));
            let toml_path = dir.join("taut.toml");
            if !toml_path.exists() {
                eprintln!("error: missing `{}`", toml_path.display());
                return ExitCode::from(1);
            }
            match taut_syntax::format_dep_tree(&dir) {
                Ok(tree) => {
                    print!("{}", tree);
                    if dir.join("taut.lock").exists() {
                        match taut_syntax::verify_lockfile(&dir) {
                            Ok(count) => {
                                println!("PASS: manifest & {} locked dependency(ies) verified in `{}`", count, dir.display());
                                ExitCode::SUCCESS
                            }
                            Err(e) => {
                                eprintln!("lockfile mismatch: {}", e);
                                ExitCode::from(1)
                            }
                        }
                    } else {
                        println!("PASS: manifest valid in `{}` (run `taut pkg lock` to generate `taut.lock`)", dir.display());
                        ExitCode::SUCCESS
                    }
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        other => {
            eprintln!("unknown `taut pkg` command `{}` (expected init|lock|verify|tree|update|audit|export-repo|add|sync|vendor|publish|search|login|logout|serve|check|info)", other);
            ExitCode::from(2)
        }
    }
}

fn handle_registry_http_conn(
    mut stream: std::net::TcpStream,
    reg_dir: &Path,
    required_token: Option<&str>,
) {
    use std::io::{Read, Write};
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }
    let Some(he) = header_end else {
        return;
    };
    let hdr_str = String::from_utf8_lossy(&buf[..he - 4]);
    let req_line = hdr_str.lines().next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");
    let body = &buf[he..buf.len().min(he + content_len)];

    let write_resp = |stream: &mut std::net::TcpStream, status: &str, ctype: &str, data: &[u8]| {
        let head = format!(
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            status,
            ctype,
            data.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(data);
        let _ = stream.flush();
    };

    if let Some(expected_tok) = required_token {
        let mut auth_ok = false;
        for line in hdr_str.lines().skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("authorization") {
                    if let Some(provided) = v.trim().strip_prefix("Bearer ") {
                        if provided.trim() == expected_tok {
                            auth_ok = true;
                        }
                    }
                }
            }
        }
        if !auth_ok {
            write_resp(&mut stream, "401 Unauthorized", "text/plain", b"Bearer token required");
            return;
        }
    }

    if method == "GET" && path == "/index.json" {
        let idx = fs::read(reg_dir.join("index.json")).unwrap_or_else(|_| b"[]".to_vec());
        write_resp(&mut stream, "200 OK", "application/json", &idx);
        return;
    }
    if let Some(rest) = path.strip_prefix("/packages/") {
        if let Some((pkg_name, pkg_ver)) = rest.split_once('/') {
            if pkg_name.contains("..") || pkg_ver.contains("..") || pkg_name.is_empty() || pkg_ver.is_empty() {
                write_resp(&mut stream, "400 Bad Request", "text/plain", b"invalid package path");
                return;
            }
            let bundle_path = reg_dir
                .join("bundles")
                .join(pkg_name)
                .join(format!("{}.json", pkg_ver));
            if method == "GET" {
                match fs::read(&bundle_path) {
                    Ok(bytes) => write_resp(&mut stream, "200 OK", "application/json", &bytes),
                    Err(_) => write_resp(&mut stream, "404 Not Found", "text/plain", b"not found"),
                }
                return;
            }
            if method == "PUT" || method == "POST" {
                let parsed: Result<serde_json::Value, _> = serde_json::from_slice(body);
                let Ok(val) = parsed else {
                    write_resp(&mut stream, "400 Bad Request", "text/plain", b"invalid json");
                    return;
                };
                let digest = val
                    .get("digest")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if let Some(p) = bundle_path.parent() {
                    let _ = fs::create_dir_all(p);
                }
                if fs::write(&bundle_path, body).is_err() {
                    write_resp(&mut stream, "500 Internal Server Error", "text/plain", b"write failed");
                    return;
                }
                let idx_path = reg_dir.join("index.json");
                let mut entries: Vec<serde_json::Value> = fs::read_to_string(&idx_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or_default();
                entries.retain(|e| {
                    !(e.get("name").and_then(|v| v.as_str()) == Some(pkg_name)
                        && e.get("version").and_then(|v| v.as_str()) == Some(pkg_ver))
                });
                entries.push(serde_json::json!({
                    "name": pkg_name,
                    "version": pkg_ver,
                    "digest": digest,
                    "url": format!("/packages/{}/{}", pkg_name, pkg_ver),
                }));
                let _ = fs::write(&idx_path, serde_json::to_string_pretty(&entries).unwrap());
                write_resp(&mut stream, "200 OK", "application/json", b"{\"ok\":true}");
                return;
            }
        }
    }
    write_resp(&mut stream, "404 Not Found", "text/plain", b"not found");
}


#[cfg(test)]
mod pkg_registry_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    static PKG_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn step7_http_and_git_remote_package_registry() {
        let _pkg_lock = PKG_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("taut_step7_pkg_reg_{}", pid));
        let _ = fs::remove_dir_all(&root);
        let reg_dir = root.join("registry");
        let cache_dir = root.join("cache");
        let pub_pkg = root.join("reg_math");
        let git_pkg = root.join("git_util_repo");
        let app_dir = root.join("consumer_app");
        fs::create_dir_all(&reg_dir).unwrap();
        fs::create_dir_all(&pub_pkg).unwrap();
        fs::create_dir_all(&git_pkg).unwrap();
        fs::create_dir_all(&app_dir).unwrap();

        // 1. Start live local HTTP package registry server
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind http registry");
        let addr = listener.local_addr().unwrap();
        let reg_url = format!("http://{}", addr);
        let _ = listener.set_nonblocking(true);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let reg_bg = reg_dir.clone();
        let server = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        handle_registry_http_conn(stream, &reg_bg, None);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        // 2. Create and publish `reg_math@1.2.0` to HTTP registry
        fs::write(
            pub_pkg.join("taut.toml"),
            "[package]\nname = \"reg_math\"\nversion = \"1.2.0\"\n",
        )
        .unwrap();
        fs::write(
            pub_pkg.join("math.taut"),
            "pub pure fn add_hundred(x Int) Int { x + 100 }\n",
        )
        .unwrap();
        let pub_rc = cmd_pkg(&[
            "publish".into(),
            pub_pkg.to_string_lossy().into_owned(),
            "--registry".into(),
            reg_url.clone(),
        ]);
        assert_eq!(pub_rc, ExitCode::SUCCESS, "HTTP publish failed");

        let search_rc = cmd_pkg(&[
            "search".into(),
            "reg_math".into(),
            "--registry".into(),
            reg_url.clone(),
        ]);
        assert_eq!(search_rc, ExitCode::SUCCESS, "HTTP search failed");

        // 3. Create real local Git repo with 2 commits; pin app to commit 1 (non-HEAD!)
        fs::write(
            git_pkg.join("taut.toml"),
            "[package]\nname = \"git_util\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        fs::write(
            git_pkg.join("util.taut"),
            "pub pure fn base_val() Int { 10 }\n",
        )
        .unwrap();
        let run_git = |args: &[&str]| -> String {
            let out = std::process::Command::new("git")
                .current_dir(&git_pkg)
                .env("GIT_AUTHOR_NAME", "Taut Test")
                .env("GIT_AUTHOR_EMAIL", "test@taut.local")
                .env("GIT_COMMITTER_NAME", "Taut Test")
                .env("GIT_COMMITTER_EMAIL", "test@taut.local")
                .args(args)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };
        run_git(&["init", "-b", "main"]);
        run_git(&["add", "."]);
        run_git(&["commit", "-m", "v1"]);
        let rev1 = run_git(&["rev-parse", "HEAD"]);
        // Commit 2 changes return value to 999 so pinning rev1 proves exact checkout!
        fs::write(
            git_pkg.join("util.taut"),
            "pub pure fn base_val() Int { 999 }\n",
        )
        .unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-m", "v2"]);

        // 4. Create consumer_app depending on BOTH HTTP registry dep & pinned Git dep
        fs::write(
            app_dir.join("taut.toml"),
            format!(
                "[package]\nname = \"consumer_app\"\nversion = \"0.1.0\"\n\n[dependencies.reg_math]\nversion = \"^1.0.0\"\nregistry = \"{}\"\n\n[dependencies.git_util]\ngit = \"{}\"\nrev = \"{}\"\n",
                reg_url,
                git_pkg.display(),
                rev1
            ),
        )
        .unwrap();
        fs::write(
            app_dir.join("main.taut"),
            "import reg_math\nimport git_util\n\npub fn main() Int {\n    reg_math.add_hundred(git_util.base_val())\n}\n",
        )
        .unwrap();

        // Sync both remote deps into isolated cache dir
        // Safety: test-scoped cache env var
        let prev_cache = env::var("TAUT_CACHE_DIR").ok();
        unsafe { env::set_var("TAUT_CACHE_DIR", &cache_dir); }

        let synced = taut_syntax::sync_all_dependencies(&app_dir, Some(&reg_url))
            .expect("sync HTTP + git dependencies");
        assert_eq!(synced.len(), 2, "expected 2 synced deps: {:?}", synced);

        // Lock & verify lockfile
        let (lock_txt, lock_cnt) = taut_syntax::generate_lockfile(&app_dir).expect("generate lockfile");
        assert_eq!(lock_cnt, 3, "consumer_app + reg_math + git_util");
        fs::write(app_dir.join("taut.lock"), &lock_txt).unwrap();
        assert_eq!(taut_syntax::verify_lockfile(&app_dir).unwrap(), 3);

        // Load, formally verify, JIT, and verify exact result `10 + 100 == 110`!
        let prog = taut_syntax::load_package(&app_dir.join("main.taut"), taut_syntax::LoadMode::Production)
            .expect("load consumer_app with remote deps");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "consumer_app verify failed: {:?}", rep.diagnostics);
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT consumer_app");
        assert_eq!(jit.call_0("main").unwrap(), 110);

        // Tamper with synced registry dependency -> verify_lockfile MUST Fail-Closed!
        let reg_cached_math = synced
            .iter()
            .find(|(n, _)| n == "reg_math")
            .unwrap()
            .1
            .join("math.taut");
        fs::write(&reg_cached_math, "pub pure fn add_hundred(x Int) Int { x + 9999 }\n").unwrap();
        assert!(
            taut_syntax::verify_lockfile(&app_dir).is_err(),
            "tampered registry package MUST fail lockfile SHA-256 verification"
        );

        // Restore env & shut down server
        match prev_cache {
            Some(v) => unsafe { env::set_var("TAUT_CACHE_DIR", v); },
            None => unsafe { env::remove_var("TAUT_CACHE_DIR"); },
        }
        stop.store(true, Ordering::Relaxed);
        let _ = server.join();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pkg_private_auth_transitive_semver_conflict_patch_and_vendor() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let _pkg_lock = PKG_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!(
            "taut_pkg_private_e2e_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let reg_dir = root.join("private_reg");
        let cache_dir = root.join("cache");
        let creds_file = root.join("credentials.toml");
        fs::create_dir_all(&reg_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let prev_cache = env::var("TAUT_CACHE_DIR").ok();
        let prev_creds = env::var("TAUT_CREDENTIALS_FILE").ok();
        let prev_tok = env::var("TAUT_REGISTRY_TOKEN").ok();
        unsafe {
            env::set_var("TAUT_CACHE_DIR", &cache_dir);
            env::set_var("TAUT_CREDENTIALS_FILE", &creds_file);
            env::remove_var("TAUT_REGISTRY_TOKEN");
        }

        // 1. Start authenticated private HTTP registry (Bearer token required!)
        let secret_token = "corp_secret_tok_987654";
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind private reg");
        let addr = listener.local_addr().unwrap();
        let reg_url = format!("http://{}", addr);
        let _ = listener.set_nonblocking(true);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let reg_bg = reg_dir.clone();
        let tok_bg = secret_token.to_string();
        let server = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        handle_registry_http_conn(stream, &reg_bg, Some(&tok_bg));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        // 2. Create pkg_c@1.9.0, pkg_c@1.10.0 (with companion .c file!), pkg_c@2.0.0, and private guard test
        let pkg_c_19 = root.join("src_c_19");
        let pkg_c_110 = root.join("src_c_110");
        let pkg_c_20 = root.join("src_c_20");
        let pkg_priv = root.join("src_priv");
        for d in [&pkg_c_19, &pkg_c_110, &pkg_c_20, &pkg_priv] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(pkg_c_19.join("taut.toml"), "[package]\nname = \"pkg_c\"\nversion = \"1.9.0\"\n").unwrap();
        fs::write(pkg_c_19.join("c.taut"), "pub pure fn c_ver() Int { 19 }\n").unwrap();

        fs::write(
            pkg_c_110.join("taut.toml"),
            format!(
                "[package]\nname = \"pkg_c\"\nversion = \"1.10.0\"\nprivate = true\npublish_registries = [\"corp\"]\n\n[registries.corp]\nurl = \"{}\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(pkg_c_110.join("c.taut"), "pub pure fn c_ver() Int { 110 }\n").unwrap();
        fs::write(pkg_c_110.join("native_helper.c"), "int c_native_magic(void) { return 777; }\n").unwrap();

        fs::write(pkg_c_20.join("taut.toml"), "[package]\nname = \"pkg_c\"\nversion = \"2.0.0\"\n").unwrap();
        fs::write(pkg_c_20.join("c.taut"), "pub pure fn c_ver() Int { 200 }\n").unwrap();

        fs::write(pkg_priv.join("taut.toml"), "[package]\nname = \"secret_only\"\nversion = \"0.1.0\"\nprivate = true\n").unwrap();
        fs::write(pkg_priv.join("s.taut"), "pub pure fn s() Int { 1 }\n").unwrap();

        // 2a. Unauthenticated publish MUST fail (401 Unauthorized)
        assert_ne!(
            cmd_pkg(&["publish".into(), pkg_c_19.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS,
            "unauthenticated publish to private registry MUST fail"
        );

        // 2b. Login via `taut pkg login` -> stores 0600 token in credentials.toml
        assert_eq!(
            cmd_pkg(&["login".into(), "--registry".into(), reg_url.clone(), "--token".into(), secret_token.into()]),
            ExitCode::SUCCESS
        );

        // 2c. Private package without allow-listed registry MUST be blocked from accidental publish!
        assert_ne!(
            cmd_pkg(&["publish".into(), pkg_priv.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS,
            "private=true package MUST be blocked unless allow-listed or --allow-private"
        );

        // 2d. Publish pkg_c@1.9.0, pkg_c@1.10.0 (via named `corp` allow-list!), pkg_c@2.0.0
        assert_eq!(
            cmd_pkg(&["publish".into(), pkg_c_19.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS
        );
        assert_eq!(
            cmd_pkg(&["publish".into(), pkg_c_110.to_string_lossy().into_owned(), "--registry".into(), "corp".into()]),
            ExitCode::SUCCESS
        );
        assert_eq!(
            cmd_pkg(&["publish".into(), pkg_c_20.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS
        );

        // 3. Publish pkg_b@1.0.0 depending transitively on pkg_c ^1.0.0
        let pkg_b = root.join("src_b");
        fs::create_dir_all(&pkg_b).unwrap();
        fs::write(
            pkg_b.join("taut.toml"),
            format!(
                "[package]\nname = \"pkg_b\"\nversion = \"1.0.0\"\n\n[dependencies.pkg_c]\nversion = \"^1.0.0\"\nregistry = \"{}\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(
            pkg_b.join("b.taut"),
            "import pkg_c\npub pure fn from_b() Int { pkg_c.c_ver() + 1 }\n",
        )
        .unwrap();
        assert_eq!(
            cmd_pkg(&["publish".into(), pkg_b.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS
        );

        // 4. Consumer app depends ONLY on pkg_b (via named `[registries.corp]`) -> transitive sync pulls pkg_b@1.0.0 AND pkg_c@1.10.0 (> 1.9.0!) + companion .c file!
        let app_dir = root.join("app_transitive");
        fs::create_dir_all(&app_dir).unwrap();
        fs::write(
            app_dir.join("taut.toml"),
            format!(
                "[package]\nname = \"app_transitive\"\nversion = \"0.1.0\"\n\n[registries.corp]\nurl = \"{}\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"corp\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(
            app_dir.join("main.taut"),
            "import pkg_b\npub fn main() Int { pkg_b.from_b() }\n",
        )
        .unwrap();

        let synced = taut_syntax::sync_dependencies_with_options(&app_dir, None, false)
            .expect("transitive private sync failed");
        assert_eq!(synced.len(), 2, "expected pkg_b + transitive pkg_c: {:?}", synced);
        let c_synced_dir = synced.iter().find(|(n, _)| n == "pkg_c").unwrap().1.clone();
        assert!(
            c_synced_dir.to_string_lossy().contains("1.10.0"),
            "SemVer must select 1.10.0 over 1.9.0, got {:?}",
            c_synced_dir
        );
        assert!(
            c_synced_dir.join("native_helper.c").is_file(),
            "companion FFI .c file must be packed & unpacked with registry bundle"
        );

        // Lockfile captures full 3-package transitive graph!
        let (lock_txt, lock_cnt) = taut_syntax::generate_lockfile(&app_dir).expect("lockfile");
        assert_eq!(lock_cnt, 3, "expected app + pkg_b + pkg_c in lockfile:\n{}", lock_txt);
        fs::write(app_dir.join("taut.lock"), &lock_txt).unwrap();
        assert_eq!(taut_syntax::verify_lockfile(&app_dir).unwrap(), 3);

        // Compile & JIT -> must return 110 + 1 = 111 (proving 1.10.0 was loaded transitively!)
        let prog = taut_syntax::load_package(&app_dir.join("main.taut"), taut_syntax::LoadMode::Production)
            .expect("load transitive app");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT transitive app");
        assert_eq!(jit.call_0("main").unwrap(), 111);

        // 5. Vendor + Offline sync works without network!
        let vendored = taut_syntax::vendor_dependencies(&app_dir, None).expect("vendor deps");
        assert_eq!(vendored.len(), 2);
        assert!(app_dir.join(".taut/deps/pkg_c/native_helper.c").is_file());
        taut_syntax::sync_dependencies_with_options(&app_dir, None, true)
            .expect("offline sync must succeed with vendored deps");

        // 6. Diamond SemVer conflict (`pkg_b` needs `pkg_c ^1.0.0`, `app_conflict` needs `pkg_c ^2.0.0`) -> MUST fail fast!
        let conflict_dir = root.join("app_conflict");
        fs::create_dir_all(&conflict_dir).unwrap();
        fs::write(
            conflict_dir.join("taut.toml"),
            format!(
                "[package]\nname = \"app_conflict\"\nversion = \"0.1.0\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"{0}\"\n\n[dependencies.pkg_c]\nversion = \"^2.0.0\"\nregistry = \"{0}\"\n",
                reg_url
            ),
        )
        .unwrap();
        let conflict_err = taut_syntax::sync_dependencies_with_options(&conflict_dir, None, false)
            .expect_err("diamond SemVer conflict MUST error");
        assert!(
            conflict_err.contains("conflict"),
            "expected diamond conflict diagnostic, got: {}",
            conflict_err
        );

        // 7. Root `[patch.pkg_c]` cleanly overrides transitive `pkg_c` without touching `pkg_b`!
        let patch_c = root.join("local_patch_c");
        fs::create_dir_all(&patch_c).unwrap();
        fs::write(patch_c.join("taut.toml"), "[package]\nname = \"pkg_c\"\nversion = \"1.10.1\"\n").unwrap();
        fs::write(patch_c.join("c.taut"), "pub pure fn c_ver() Int { 500 }\n").unwrap();
        fs::write(
            app_dir.join("taut.toml"),
            format!(
                "[package]\nname = \"app_transitive\"\nversion = \"0.1.0\"\n\n[registries.corp]\nurl = \"{}\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"corp\"\n\n[patch.pkg_c]\npath = \"../local_patch_c\"\n",
                reg_url
            ),
        )
        .unwrap();
        let patched_prog = taut_syntax::load_package(&app_dir.join("main.taut"), taut_syntax::LoadMode::Production)
            .expect("load patched app");
        let patched_jit = taut_codegen::JitProgram::compile(&patched_prog).expect("JIT patched app");
        assert_eq!(patched_jit.call_0("main").unwrap(), 501, "[patch.pkg_c] must override transitive dep");

        // Logout & restore env
        assert_eq!(cmd_pkg(&["logout".into(), "--registry".into(), reg_url.clone()]), ExitCode::SUCCESS);
        match prev_cache {
            Some(v) => unsafe { env::set_var("TAUT_CACHE_DIR", v); },
            None => unsafe { env::remove_var("TAUT_CACHE_DIR"); },
        }
        match prev_creds {
            Some(v) => unsafe { env::set_var("TAUT_CREDENTIALS_FILE", v); },
            None => unsafe { env::remove_var("TAUT_CREDENTIALS_FILE"); },
        }
        match prev_tok {
            Some(v) => unsafe { env::set_var("TAUT_REGISTRY_TOKEN", v); },
            None => unsafe { env::remove_var("TAUT_REGISTRY_TOKEN"); },
        }
        stop.store(true, Ordering::Relaxed);
        let _ = server.join();
        let _ = fs::remove_dir_all(&root);
    }
}
