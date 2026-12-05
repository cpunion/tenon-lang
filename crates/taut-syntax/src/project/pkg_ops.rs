use super::*;

// ---------------------------------------------------------------------------
// Package Manager: Deterministic `taut.lock` Generation, Verification & Tree
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LockedPackage {
    pub name: String,
    pub version: String,
    pub source: String,
    pub sha256: String,
    pub deps: Vec<String>,
}

pub fn hash_package_dir(dir: &Path) -> Result<String, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    collect_pkg_files(dir, dir, &mut files)?;
    files.sort();
    let mut hasher = Sha256::new();
    for f in files {
        let rel = f
            .strip_prefix(dir)
            .unwrap_or(&f)
            .to_string_lossy()
            .replace('\\', "/");
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        let bytes = fs::read(&f)
            .map_err(|e| format!("failed to hash `{}`: {}", f.display(), e))?;
        hasher.update(&bytes);
        hasher.update(b"\n");
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub(super) fn is_package_asset_file(fname: &str) -> bool {
    if fname == "taut.toml" || fname == "README.md" || fname == "LICENSE" {
        return true;
    }
    matches!(
        Path::new(fname).extension().and_then(|e| e.to_str()),
        Some(
            "taut" | "c"
                | "h"
                | "cc"
                | "cpp"
                | "hpp"
                | "m"
                | "mm"
                | "metal"
                | "wgsl"
                | "cu"
                | "cuh"
                | "glsl"
                | "vert"
                | "frag"
                | "comp"
                | "py"
                | "pyi"
                | "ts"
                | "js"
        )
    )
}

pub(super) fn collect_pkg_files(root: &Path, cur: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(cur)
        .map_err(|e| format!("failed to read `{}`: {}", cur.display(), e))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.starts_with('.') || name == "target" || name == "node_modules" {
                continue;
            }
            if p != root && p.join("taut.toml").is_file() {
                continue;
            }
            collect_pkg_files(root, &p, out)?;
        } else if p.is_file() {
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if is_package_asset_file(fname) {
                out.push(p);
            }
        }
    }
    if cur == root {
        if let Ok(Some(m)) = TautManifest::load_from_dir(root) {
            for extra in &m.include {
                let ep = root.join(extra);
                if ep.is_file() && !out.contains(&ep) {
                    out.push(ep);
                }
            }
        }
    }
    Ok(())
}

pub(super) fn git_head_commit(dir: &Path) -> Option<String> {
    let out = std::process::Command::new("git")
        .current_dir(dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

pub(super) fn resolve_locked_graph(
    dir: &Path,
    visited: &mut BTreeMap<String, LockedPackage>,
) -> Result<(), String> {
    let root_manifest = TautManifest::load_from_dir(dir)?;
    let ws_manifest = find_enclosing_workspace(dir)?;
    let mut patches: BTreeMap<String, (PathBuf, DepSpec)> = BTreeMap::new();
    if let Some(ws) = &ws_manifest {
        for (k, v) in &ws.patches {
            patches.insert(k.clone(), (ws.root_dir.clone(), v.clone()));
        }
    }
    if let Some(rm) = &root_manifest {
        for (k, v) in &rm.patches {
            patches.insert(k.clone(), (rm.root_dir.clone(), v.clone()));
        }
    }
    resolve_locked_graph_inner(dir, None, None, &patches, visited)
}

pub(super) fn resolve_locked_graph_inner(
    dir: &Path,
    override_name: Option<&str>,
    override_source: Option<String>,
    patches: &BTreeMap<String, (PathBuf, DepSpec)>,
    visited: &mut BTreeMap<String, LockedPackage>,
) -> Result<(), String> {
    let manifest = TautManifest::load_from_dir(dir)?
        .ok_or_else(|| format!("no `taut.toml` found in `{}`", dir.display()))?;
    let pkg_name = if let Some(ov) = override_name {
        ov.to_string()
    } else if manifest.name.is_empty() {
        dir.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("root")
            .to_string()
    } else {
        manifest.name.clone()
    };
    if visited.contains_key(&pkg_name) {
        return Ok(());
    }
    let version = if manifest.version.is_empty() {
        "0.1.0".to_string()
    } else {
        manifest.version.clone()
    };
    let digest = hash_package_dir(dir)?;
    let dep_names: Vec<String> = manifest.dependencies.keys().cloned().collect();
    visited.insert(
        pkg_name.clone(),
        LockedPackage {
            name: pkg_name,
            version,
            source: override_source.unwrap_or_else(|| "path:.".to_string()),
            sha256: digest,
            deps: dep_names,
        },
    );
    for (dep_name, raw_spec) in &manifest.dependencies {
        let (base_dir, spec): (&Path, &DepSpec) = if let Some((pr, ps)) = patches.get(dep_name) {
            (pr.as_path(), ps)
        } else {
            (dir, raw_spec)
        };
        if !spec.path.is_empty() {
            let dep_dir = base_dir.join(&spec.path);
            let canon = fs::canonicalize(&dep_dir).unwrap_or(dep_dir);
            if canon.join("taut.toml").is_file() {
                resolve_locked_graph_inner(
                    &canon,
                    Some(dep_name),
                    Some(format!("path:{}", spec.path)),
                    patches,
                    visited,
                )?;
            } else {
                let dhash = if canon.is_dir() {
                    hash_package_dir(&canon)?
                } else {
                    "missing".into()
                };
                visited.entry(dep_name.clone()).or_insert(LockedPackage {
                    name: dep_name.clone(),
                    version: spec.version.clone().unwrap_or_else(|| "0.1.0".into()),
                    source: format!("path:{}", spec.path),
                    sha256: dhash,
                    deps: vec![],
                });
            }
        } else if let Some(git_url) = &spec.git {
            let synced_dir = resolve_dep_dir(base_dir, dep_name, spec);
            if let Some(d) = synced_dir.as_ref().filter(|p| p.is_dir()) {
                let pinned_rev = git_head_commit(d)
                    .or_else(|| spec.rev.clone())
                    .unwrap_or_else(|| "HEAD".into());
                let src_label = format!("git:{}#{}", git_url, pinned_rev);
                if d.join("taut.toml").is_file() {
                    resolve_locked_graph_inner(d, Some(dep_name), Some(src_label), patches, visited)?;
                } else {
                    let sha = hash_package_dir(d)?;
                    visited.entry(dep_name.clone()).or_insert(LockedPackage {
                        name: dep_name.clone(),
                        version: spec.version.clone().unwrap_or_else(|| "0.0.0".into()),
                        source: src_label,
                        sha256: sha,
                        deps: vec![],
                    });
                }
            } else {
                let mut h = Sha256::new();
                h.update(git_url.as_bytes());
                if let Some(r) = &spec.rev {
                    h.update(b"@");
                    h.update(r.as_bytes());
                }
                let sha = format!("{:x}", h.finalize());
                visited.entry(dep_name.clone()).or_insert(LockedPackage {
                    name: dep_name.clone(),
                    version: spec.version.clone().unwrap_or_else(|| "0.0.0".into()),
                    source: format!(
                        "git:{}{}",
                        git_url,
                        spec.rev.as_ref().map(|r| format!("#{}", r)).unwrap_or_default()
                    ),
                    sha256: sha,
                    deps: vec![],
                });
            }
        } else if let Some(ver) = &spec.version {
            let synced_dir = resolve_dep_dir(base_dir, dep_name, spec);
            let reg_label = spec.registry.as_deref().unwrap_or("default");
            if let Some(d) = synced_dir.as_ref().filter(|p| p.is_dir()) {
                let resolved_ver = TautManifest::load_from_dir(d)
                    .ok()
                    .flatten()
                    .map(|m| m.version)
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| ver.clone());
                let src_label = format!("registry:{}#{}", reg_label, resolved_ver);
                if d.join("taut.toml").is_file() {
                    resolve_locked_graph_inner(d, Some(dep_name), Some(src_label), patches, visited)?;
                } else {
                    let sha = hash_package_dir(d)?;
                    visited.entry(dep_name.clone()).or_insert(LockedPackage {
                        name: dep_name.clone(),
                        version: resolved_ver,
                        source: src_label,
                        sha256: sha,
                        deps: vec![],
                    });
                }
            } else {
                visited.entry(dep_name.clone()).or_insert(LockedPackage {
                    name: dep_name.clone(),
                    version: ver.clone(),
                    source: format!("registry:{}#{}", reg_label, ver),
                    sha256: "unsynced".into(),
                    deps: vec![],
                });
            }
        }
    }
    Ok(())
}

/// Generates a deterministic `taut.lock` TOML string for the package at `pkg_dir`.
pub fn generate_lockfile(pkg_dir: &Path) -> Result<(String, usize), String> {
    let canon = fs::canonicalize(pkg_dir).unwrap_or_else(|_| pkg_dir.to_path_buf());
    let mut graph = BTreeMap::new();
    resolve_locked_graph(&canon, &mut graph)?;
    let mut out = String::from("# Generated by `taut pkg lock` — do not edit manually\nversion = 1\n\n");
    for pkg in graph.values() {
        out.push_str("[[package]]\n");
        out.push_str(&format!("name = \"{}\"\n", pkg.name));
        out.push_str(&format!("version = \"{}\"\n", pkg.version));
        out.push_str(&format!("source = \"{}\"\n", pkg.source));
        out.push_str(&format!("sha256 = \"{}\"\n", pkg.sha256));
        if !pkg.deps.is_empty() {
            let ds: Vec<String> = pkg.deps.iter().map(|d| format!("\"{}\"", d)).collect();
            out.push_str(&format!("dependencies = [{}]\n", ds.join(", ")));
        }
        out.push('\n');
    }
    Ok((out, graph.len()))
}

/// Parses `[[package]]` entries from a `taut.lock` file into a map of `name -> LockedPackage`.
pub fn parse_lockfile_packages(lock_text: &str) -> BTreeMap<String, LockedPackage> {
    let mut map = BTreeMap::new();
    let mut cur: Option<LockedPackage> = None;
    let flush = |cur: &mut Option<LockedPackage>, map: &mut BTreeMap<String, LockedPackage>| {
        if let Some(p) = cur.take() {
            if !p.name.is_empty() {
                map.insert(p.name.clone(), p);
            }
        }
    };
    for raw in lock_text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[package]]" {
            flush(&mut cur, &mut map);
            cur = Some(LockedPackage {
                name: String::new(),
                version: String::new(),
                source: String::new(),
                sha256: String::new(),
                deps: Vec::new(),
            });
            continue;
        }
        if let Some(ref mut p) = cur {
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim();
                let val = v.trim().trim_matches('"').to_string();
                match key {
                    "name" => p.name = val,
                    "version" => p.version = val,
                    "source" => p.source = val,
                    "sha256" => p.sha256 = val,
                    _ => {}
                }
            }
        }
    }
    flush(&mut cur, &mut map);
    map
}

/// Verifies a packed JSON registry bundle against its expected SHA-256 hex digest (Fail-Closed).
pub fn verify_package_bundle_integrity(bundle_bytes: &[u8], expected_sha256: &str) -> Result<(), String> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!(
            "FAIL-CLOSED: invalid expected SHA-256 digest `{}` (must be 64 hex chars)",
            expected_sha256
        ));
    }
    let mut hasher = Sha256::new();
    hasher.update(bundle_bytes);
    let actual = format!("{:x}", hasher.finalize());
    if actual != expected {
        return Err(format!(
            "FAIL-CLOSED: bundle SHA-256 mismatch (expected {}, got {})",
            expected, actual
        ));
    }
    Ok(())
}

/// Verifies that the current package tree matches `taut.lock` SHA-256 digests (Fail-Closed).
/// Reports per-package SHA-256 mismatches, missing/extra packages, and rejects placeholder
/// (`"unsynced"` / `"missing"`) digests.
pub fn verify_lockfile(pkg_dir: &Path) -> Result<usize, String> {
    let lock_path = pkg_dir.join("taut.lock");
    let existing = fs::read_to_string(&lock_path)
        .map_err(|_| format!("`{}` not found; run `taut pkg lock` first", lock_path.display()))?;
    let canon = fs::canonicalize(pkg_dir).unwrap_or_else(|_| pkg_dir.to_path_buf());
    let mut actual_graph = BTreeMap::new();
    resolve_locked_graph(&canon, &mut actual_graph)?;

    let locked_graph = parse_lockfile_packages(&existing);
    let mut issues: Vec<String> = Vec::new();
    for (name, locked) in &locked_graph {
        if locked.sha256 == "unsynced" || locked.sha256 == "missing" || locked.sha256.len() != 64 {
            issues.push(format!(
                "package `{}` has non-verified placeholder digest `{}` in `taut.lock`",
                name, locked.sha256
            ));
            continue;
        }
        match actual_graph.get(name) {
            None => issues.push(format!(
                "locked package `{}` is no longer present in dependency graph",
                name
            )),
            Some(actual) => {
                if actual.sha256 != locked.sha256 {
                    issues.push(format!(
                        "SHA-256 mismatch for package `{}` (locked={} vs actual={})",
                        name, locked.sha256, actual.sha256
                    ));
                } else if actual.version != locked.version {
                    issues.push(format!(
                        "version mismatch for package `{}` (locked={} vs actual={})",
                        name, locked.version, actual.version
                    ));
                }
            }
        }
    }
    for name in actual_graph.keys() {
        if !locked_graph.contains_key(name) {
            issues.push(format!(
                "unlocked package `{}` present on disk but missing from `taut.lock`",
                name
            ));
        }
    }
    if !issues.is_empty() {
        return Err(format!(
            "FAIL-CLOSED: `taut.lock` SHA-256 integrity check failed in `{}`:\n  - {}\n(re-run `taut pkg lock` after auditing changes)",
            pkg_dir.display(),
            issues.join("\n  - ")
        ));
    }

    let (fresh, count) = generate_lockfile(pkg_dir)?;
    if existing.trim() != fresh.trim() {
        return Err(format!(
            "FAIL-CLOSED: `taut.lock` drift detected in `{}` (re-run `taut pkg lock` after auditing changes)",
            pkg_dir.display()
        ));
    }
    Ok(count)
}

/// Formats a human-readable dependency tree for `taut pkg tree`.
pub fn format_dep_tree(pkg_dir: &Path) -> Result<String, String> {
    let canon = fs::canonicalize(pkg_dir).unwrap_or_else(|_| pkg_dir.to_path_buf());
    let mut graph = BTreeMap::new();
    resolve_locked_graph(&canon, &mut graph)?;
    let manifest = TautManifest::load_from_dir(&canon)?
        .ok_or_else(|| format!("no `taut.toml` found in `{}`", canon.display()))?;
    let root_name = if manifest.name.is_empty() {
        canon
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("root")
            .to_string()
    } else {
        manifest.name
    };
    let mut out = String::new();
    pub(super) fn render(
        name: &str,
        graph: &BTreeMap<String, LockedPackage>,
        indent: usize,
        out: &mut String,
        seen: &mut BTreeSet<String>,
    ) {
        let pad = "  ".repeat(indent);
        if let Some(pkg) = graph.get(name) {
            let short_hash = &pkg.sha256[..pkg.sha256.len().min(12)];
            out.push_str(&format!(
                "{}{} v{} ({}…)\n",
                pad, pkg.name, pkg.version, short_hash
            ));
            if seen.insert(name.to_string()) {
                for dep in &pkg.deps {
                    render(dep, graph, indent + 1, out, seen);
                }
            }
        }
    }
    let mut seen = BTreeSet::new();
    render(&root_name, &graph, 0, &mut out, &mut seen);
    Ok(out)
}

/// Result of `taut pkg audit` — validates manifest hygiene, split-repo assets,
/// secret-leak prevention, and fail-closed `taut.lock` SHA-256 integrity.
#[derive(Debug, Clone)]
pub struct PackageAuditReport {
    pub package: String,
    pub version: String,
    pub ok: bool,
    pub dep_count: usize,
    pub locked_count: usize,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

pub(super) fn url_leaks_secret(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("ghp_")
        || lower.contains("github_pat_")
        || lower.contains("glpat-")
        || lower.contains("x-access-token:")
        || lower.contains("token=")
        || lower.contains("password=")
        || lower.contains("apikey=")
        || lower.contains("secret=")
    {
        return true;
    }
    if let Some((_, rest)) = raw.split_once("://") {
        let authority = rest.split('/').next().unwrap_or("");
        if let Some((userinfo, _host)) = authority.split_once('@') {
            if userinfo.contains(':') {
                return true;
            }
        }
    }
    false
}

/// Audits a Taut package directory for manifest validity, split-repo `include` asset presence,
/// accidental embedded credentials in Git/registry URLs, and `taut.lock` SHA-256 integrity.
pub fn audit_package(pkg_dir: &Path) -> Result<PackageAuditReport, String> {
    let canon = fs::canonicalize(pkg_dir).unwrap_or_else(|_| pkg_dir.to_path_buf());
    let manifest = TautManifest::load_from_dir(&canon)?
        .ok_or_else(|| format!("no `taut.toml` found in `{}`", canon.display()))?;
    let mut warnings = Vec::new();
    let mut errors = Vec::new();

    if manifest.name.trim().is_empty() {
        errors.push("`taut.toml` missing non-empty `[package].name`".into());
    }
    if manifest.version.trim().is_empty() {
        errors.push("`taut.toml` missing `[package].version`".into());
    } else if parse_semver_triple(&manifest.version).is_none() {
        errors.push(format!(
            "`taut.toml` has non-SemVer version `{}` (expected e.g. `0.1.0`)",
            manifest.version
        ));
    }

    for rel in &manifest.include {
        let p = Path::new(rel);
        if p.is_absolute()
            || p.components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            errors.push(format!(
                "`include` path `{}` escapes package directory (must be package-relative)",
                rel
            ));
            continue;
        }
        let full = canon.join(p);
        if !full.exists() {
            errors.push(format!(
                "`include` asset `{}` does not exist in `{}`",
                rel,
                canon.display()
            ));
        }
    }

    for (rname, rcfg) in &manifest.registries {
        if url_leaks_secret(&rcfg.url) {
            errors.push(format!(
                "secret/token embedded in `[registries.{}].url` (use `auth_env` or `taut pkg login` instead)",
                rname
            ));
        }
    }
    for (dname, dspec) in manifest.dependencies.iter().chain(manifest.patches.iter()) {
        if let Some(git_url) = &dspec.git {
            if url_leaks_secret(git_url) {
                errors.push(format!(
                    "secret/token embedded in dependency `{}` git URL (use `auth_env` or SSH/credential store instead)",
                    dname
                ));
            }
        }
        if let Some(reg) = &dspec.registry {
            if url_leaks_secret(reg) {
                errors.push(format!(
                    "secret/token embedded in dependency `{}` registry URL (use `auth_env` or `taut pkg login` instead)",
                    dname
                ));
            }
        }
    }

    let mut graph = BTreeMap::new();
    let mut dep_count = 0usize;
    match resolve_locked_graph(&canon, &mut graph) {
        Ok(()) => {
            dep_count = graph.len().saturating_sub(1);
            for pkg in graph.values() {
                if pkg.sha256 == "unsynced" {
                    errors.push(format!(
                        "dependency `{}` (`{}`) is unsynced; run `taut pkg sync` or `taut pkg update`",
                        pkg.name, pkg.source
                    ));
                }
            }
        }
        Err(e) => errors.push(format!("dependency graph resolution failed: {}", e)),
    }

    let mut locked_count = 0usize;
    if canon.join("taut.lock").exists() {
        match verify_lockfile(&canon) {
            Ok(n) => locked_count = n,
            Err(e) => errors.push(e),
        }
    } else if !manifest.dependencies.is_empty() {
        warnings.push(format!(
            "`{}` declares {} dependency(ies) without `taut.lock` (run `taut pkg lock`)",
            manifest.name,
            manifest.dependencies.len()
        ));
    }

    Ok(PackageAuditReport {
        package: if manifest.name.is_empty() {
            canon
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("root")
                .to_string()
        } else {
            manifest.name
        },
        version: manifest.version,
        ok: errors.is_empty(),
        dep_count,
        locked_count,
        warnings,
        errors,
    })
}

/// Exports a workspace package into a self-contained standalone repository directory (`out_dir`)
/// with verified SHA-256 bundle unpack, `include` native shims, generated `taut.lock`, and audit pass.
pub fn export_standalone_package_repo(
    pkg_dir: &Path,
    out_dir: &Path,
) -> Result<(String, usize, String), String> {
    let audit = audit_package(pkg_dir)?;
    if !audit.ok {
        return Err(format!(
            "cannot export `{}`: audit failed: {}",
            audit.package,
            audit.errors.join("; ")
        ));
    }
    let (digest, bundle_json) = pack_package_json(pkg_dir, &audit.package, &audit.version)?;
    if out_dir.exists() {
        fs::remove_dir_all(out_dir)
            .map_err(|e| format!("failed to clear `{}`: {}", out_dir.display(), e))?;
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create `{}`: {}", out_dir.display(), e))?;
    unpack_package_json(bundle_json.as_bytes(), out_dir, Some(&digest))?;
    let (lock_content, locked_cnt) = generate_lockfile(out_dir)?;
    fs::write(out_dir.join("taut.lock"), lock_content)
        .map_err(|e| format!("failed to write exported `taut.lock`: {}", e))?;
    fs::write(out_dir.join(".gitignore"), ".taut-cache/\n.taut/\n")
        .map_err(|e| format!("failed to write `.gitignore`: {}", e))?;
    let post_audit = audit_package(out_dir)?;
    if !post_audit.ok {
        return Err(format!(
            "exported repo `{}` failed post-export audit: {}",
            audit.package,
            post_audit.errors.join("; ")
        ));
    }
    Ok((audit.package, locked_cnt, digest))
}

pub(super) fn parse_semver_triple(v: &str) -> Option<(u64, u64, u64)> {
    let clean = v.trim().trim_start_matches('v');
    let mut parts = clean.split('.');
    let maj = parts.next()?.parse::<u64>().ok()?;
    let min = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let pat = parts
        .next()
        .unwrap_or("0")
        .split('-')
        .next()
        .unwrap_or("0")
        .parse::<u64>()
        .ok()?;
    Some((maj, min, pat))
}

/// Numerical SemVer comparison (`"1.10.0" > "1.9.0"`), falling back to lexical order for non-SemVer strings.
pub fn compare_semver(a: &str, b: &str) -> std::cmp::Ordering {
    match (parse_semver_triple(a), parse_semver_triple(b)) {
        (Some(ta), Some(tb)) => ta.cmp(&tb).then_with(|| a.cmp(b)),
        (Some(_), None) => std::cmp::Ordering::Greater,
        (None, Some(_)) => std::cmp::Ordering::Less,
        (None, None) => a.cmp(b),
    }
}

/// Evaluates SemVer constraint expressions (`^1.2.0`, `~1.2.3`, `>=1.0.0`, `<2.0.0`, `1.2.3`).
pub fn semver_matches(constraint: &str, version: &str) -> bool {
    let Some((maj, min, pat)) = parse_semver_triple(version) else {
        return false;
    };
    let c = constraint.trim();
    if c.is_empty() || c == "*" {
        return true;
    }
    for clause in c.split(',') {
        let cl = clause.trim();
        let ok = if let Some(rest) = cl.strip_prefix('^') {
            parse_semver_triple(rest).is_some_and(|(cmaj, cmin, cpat)| {
                if cmaj > 0 {
                    maj == cmaj && (min, pat) >= (cmin, cpat)
                } else if cmin > 0 {
                    maj == 0 && min == cmin && pat >= cpat
                } else {
                    (maj, min, pat) == (0, 0, cpat)
                }
            })
        } else if let Some(rest) = cl.strip_prefix('~') {
            parse_semver_triple(rest)
                .is_some_and(|(cmaj, cmin, cpat)| maj == cmaj && min == cmin && pat >= cpat)
        } else if let Some(rest) = cl.strip_prefix(">=") {
            parse_semver_triple(rest).is_some_and(|t| (maj, min, pat) >= t)
        } else if let Some(rest) = cl.strip_prefix("<=") {
            parse_semver_triple(rest).is_some_and(|t| (maj, min, pat) <= t)
        } else if let Some(rest) = cl.strip_prefix('>') {
            parse_semver_triple(rest).is_some_and(|t| (maj, min, pat) > t)
        } else if let Some(rest) = cl.strip_prefix('<') {
            parse_semver_triple(rest).is_some_and(|t| (maj, min, pat) < t)
        } else if let Some(rest) = cl.strip_prefix('=') {
            parse_semver_triple(rest).is_some_and(|t| (maj, min, pat) == t)
        } else {
            parse_semver_triple(cl).is_some_and(|t| (maj, min, pat) == t)
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Returns the Taut package cache root (`TAUT_CACHE_DIR` or `$HOME/.taut/cache`).
pub fn taut_cache_root() -> PathBuf {
    if let Ok(d) = std::env::var("TAUT_CACHE_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    home.join(".taut").join("cache")
}

pub(super) fn sanitize_slug(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Resolves the local filesystem directory of a declared dependency (path, git, or registry).
pub fn resolve_dep_dir(root_dir: &Path, dep_name: &str, spec: &DepSpec) -> Option<PathBuf> {
    if !spec.path.is_empty() {
        return Some(root_dir.join(&spec.path));
    }
    let local_vendor = root_dir.join(".taut").join("deps").join(dep_name);
    if local_vendor.is_dir() {
        return Some(local_vendor);
    }
    if spec.git.is_some() {
        let rev_slug = sanitize_slug(spec.rev.as_deref().unwrap_or("HEAD"));
        return Some(
            taut_cache_root()
                .join("git")
                .join(format!("{}-{}", dep_name, rev_slug)),
        );
    }
    if let Some(ver) = &spec.version {
        let ver_slug = sanitize_slug(ver);
        let exact = taut_cache_root()
            .join("registry")
            .join(format!("{}-{}", dep_name, ver_slug));
        if exact.is_dir() {
            return Some(exact);
        }
        // Fallback: check any synced semver-matching version in cache
        let reg_cache = taut_cache_root().join("registry");
        if let Ok(rd) = fs::read_dir(&reg_cache) {
            let prefix = format!("{}-", dep_name);
            let mut matches: Vec<(String, PathBuf)> = Vec::new();
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                        if let Some(v) = fname.strip_prefix(&prefix) {
                            if semver_matches(ver, v) {
                                matches.push((v.to_string(), p));
                            }
                        }
                    }
                }
            }
            matches.sort_by(|a, b| compare_semver(&a.0, &b.0));
            if let Some((_, best)) = matches.pop() {
                return Some(best);
            }
        }
        return Some(exact);
    }
    None
}

/// Returns the credentials file path (`TAUT_CREDENTIALS_FILE` or `~/.taut/credentials.toml`).
pub fn credentials_file_path() -> PathBuf {
    if let Ok(p) = std::env::var("TAUT_CREDENTIALS_FILE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    home.join(".taut").join("credentials.toml")
}

/// Loads saved private registry / Git host tokens from `~/.taut/credentials.toml`.
pub fn load_credentials() -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let path = credentials_file_path();
    let Ok(src) = fs::read_to_string(&path) else {
        return map;
    };
    for raw_line in src.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() || line.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = unquote_toml_str(k.trim()).trim_end_matches('/').to_string();
            let val = unquote_toml_str(v.trim());
            if !key.is_empty() && !val.is_empty() {
                map.insert(key, val);
            }
        }
    }
    map
}

pub(super) fn write_credentials_map(map: &BTreeMap<String, String>) -> Result<PathBuf, String> {
    let path = credentials_file_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create `{}`: {}", parent.display(), e))?;
    }
    let mut out = String::from("# Taut private registry & Git credentials (mode 0600 — never commit)\n[tokens]\n");
    for (k, v) in map {
        out.push_str(&format!("\"{}\" = \"{}\"\n", k.replace('"', "\\\""), v.replace('"', "\\\"")));
    }
    fs::write(&path, out)
        .map_err(|e| format!("failed to write `{}`: {}", path.display(), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    }
    Ok(path)
}

/// Saves a bearer/access token for a private registry URL or Git host into `~/.taut/credentials.toml`.
pub fn save_credential(scope: &str, token: &str) -> Result<PathBuf, String> {
    let norm = scope.trim().trim_end_matches('/').to_string();
    if norm.is_empty() || token.trim().is_empty() {
        return Err("scope and token must be non-empty".into());
    }
    let mut map = load_credentials();
    map.insert(norm, token.trim().to_string());
    write_credentials_map(&map)
}

/// Removes a saved credential entry from `~/.taut/credentials.toml`.
pub fn remove_credential(scope: &str) -> Result<bool, String> {
    let norm = scope.trim().trim_end_matches('/');
    let mut map = load_credentials();
    let existed = map.remove(norm).is_some();
    if existed {
        let _ = write_credentials_map(&map)?;
    }
    Ok(existed)
}

pub(super) fn extract_url_host(url: &str) -> Option<String> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .or_else(|| url.strip_prefix("ssh://"))?;
    let host_port = rest.split('/').next().unwrap_or("");
    let host_port = host_port.rsplit('@').next().unwrap_or(host_port);
    if host_port.is_empty() {
        None
    } else {
        Some(host_port.to_string())
    }
}

/// Resolves an authentication token for a private HTTP registry or private Git repository.
/// Resolution order: explicit `auth_env` -> `TAUT_GIT_TOKEN` / `TAUT_REGISTRY_TOKEN` -> `~/.taut/credentials.toml` (URL then host).
pub fn resolve_auth_token(url: &str, auth_env: Option<&str>, is_git: bool) -> Option<String> {
    if let Some(env_name) = auth_env {
        if let Ok(v) = std::env::var(env_name) {
            if !v.trim().is_empty() {
                return Some(v.trim().to_string());
            }
        }
    }
    let global_env = if is_git { "TAUT_GIT_TOKEN" } else { "TAUT_REGISTRY_TOKEN" };
    if let Ok(v) = std::env::var(global_env) {
        if !v.trim().is_empty() {
            return Some(v.trim().to_string());
        }
    }
    let creds = load_credentials();
    let norm = url.trim().trim_end_matches('/');
    if let Some(tok) = creds.get(norm) {
        return Some(tok.clone());
    }
    // Check longest matching URL prefix (e.g. `https://pkgs.corp.internal` matches `https://pkgs.corp.internal/index.json`)
    let mut prefix_match: Option<(&str, &str)> = None;
    for (k, v) in &creds {
        if norm.starts_with(k.as_str()) {
            let next_ok = norm.len() == k.len() || norm.as_bytes().get(k.len()) == Some(&b'/');
            if next_ok && prefix_match.map(|(pk, _)| k.len() > pk.len()).unwrap_or(true) {
                prefix_match = Some((k.as_str(), v.as_str()));
            }
        }
    }
    if let Some((_, tok)) = prefix_match {
        return Some(tok.to_string());
    }
    if let Some(host_port) = extract_url_host(norm) {
        if let Some(tok) = creds.get(&host_port) {
            return Some(tok.clone());
        }
        if let Some((host_only, _)) = host_port.split_once(':') {
            if let Some(tok) = creds.get(host_only) {
                return Some(tok.clone());
            }
        }
    }
    None
}

/// Minimal HTTP/1.1 client (pure `std::net::TcpStream` for `http://`, `curl` fallback for `https://`).
pub fn http_request(
    method: &str,
    url: &str,
    body: Option<&[u8]>,
    content_type: Option<&str>,
) -> Result<(u16, Vec<u8>), String> {
    http_request_with_auth(method, url, body, content_type, None)
}

/// HTTP/1.1 client with optional `Authorization: Bearer <token>` authentication for private registries.
pub fn http_request_with_auth(
    method: &str,
    url: &str,
    body: Option<&[u8]>,
    content_type: Option<&str>,
    bearer_token: Option<&str>,
) -> Result<(u16, Vec<u8>), String> {
    if url.starts_with("https://") {
        let mut cmd = std::process::Command::new("curl");
        cmd.args(["-sS", "-X", method, "-w", "\n%{http_code}"]);
        if let Some(ct) = content_type {
            cmd.args(["-H", &format!("Content-Type: {}", ct)]);
        }
        if let Some(tok) = bearer_token {
            cmd.args(["-H", &format!("Authorization: Bearer {}", tok)]);
        }
        let mut tmp_body: Option<PathBuf> = None;
        if let Some(b) = body {
            let p = std::env::temp_dir().join(format!(
                "taut_http_body_{}.bin",
                std::process::id()
            ));
            fs::write(&p, b).map_err(|e| e.to_string())?;
            cmd.args(["--data-binary", &format!("@{}", p.display())]);
            tmp_body = Some(p);
        }
        cmd.arg(url);
        let out = cmd
            .output()
            .map_err(|e| format!("failed to invoke curl for `{}`: {}", url, e))?;
        if let Some(p) = tmp_body {
            let _ = fs::remove_file(p);
        }
        if !out.status.success() {
            return Err(format!(
                "HTTPS {} `{}` failed: {}",
                method,
                url,
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let raw = out.stdout;
        if let Some(nl) = raw.iter().rposition(|&c| c == b'\n') {
            let code_s = String::from_utf8_lossy(&raw[nl + 1..]).trim().to_string();
            let status: u16 = code_s.parse().unwrap_or(200);
            return Ok((status, raw[..nl].to_vec()));
        }
        return Ok((200, raw));
    }

    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("unsupported URL scheme `{}` (expected http:// or https://)", url))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let connect_addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{}:80", host_port)
    };
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(&connect_addr)
        .map_err(|e| format!("failed to connect to `{}`: {}", connect_addr, e))?;
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));

    let mut req = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
        method, path, host_port
    );
    if let Some(ct) = content_type {
        req.push_str(&format!("Content-Type: {}\r\n", ct));
    }
    if let Some(tok) = bearer_token {
        req.push_str(&format!("Authorization: Bearer {}\r\n", tok));
    }
    if let Some(b) = body {
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write failed: {}", e))?;
    if let Some(b) = body {
        stream
            .write_all(b)
            .map_err(|e| format!("HTTP body write failed: {}", e))?;
    }
    let _ = stream.flush();

    let mut resp = Vec::new();
    stream
        .read_to_end(&mut resp)
        .map_err(|e| format!("HTTP read failed: {}", e))?;
    let hdr_end = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| format!("malformed HTTP response from `{}`", url))?;
    let header_str = String::from_utf8_lossy(&resp[..hdr_end]);
    let status_line = header_str.lines().next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    let is_chunked = header_str
        .lines()
        .any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let raw_body = &resp[hdr_end + 4..];
    let decoded = if is_chunked {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < raw_body.len() {
            let Some(rn) = raw_body[pos..].windows(2).position(|w| w == b"\r\n") else {
                break;
            };
            let len_str = String::from_utf8_lossy(&raw_body[pos..pos + rn]);
            let chunk_len = usize::from_str_radix(len_str.split(';').next().unwrap_or("").trim(), 16)
                .unwrap_or(0);
            pos += rn + 2;
            if chunk_len == 0 || pos + chunk_len > raw_body.len() {
                break;
            }
            out.extend_from_slice(&raw_body[pos..pos + chunk_len]);
            pos += chunk_len + 2;
        }
        out
    } else {
        raw_body.to_vec()
    };
    Ok((status, decoded))
}

/// Packs a Taut package directory into a canonical JSON bundle `{name, version, digest, files}`
/// supporting BOTH UTF-8 source files AND arbitrary binary assets (`{"encoding":"base64","data":...}`),
/// and returns `(sha256_digest, bundle_json)`.
pub fn pack_package_json(dir: &Path, name: &str, version: &str) -> Result<(String, String), String> {
    let digest = hash_package_dir(dir)?;
    let mut files_list: Vec<PathBuf> = Vec::new();
    collect_pkg_files(dir, dir, &mut files_list)?;
    files_list.sort();
    let mut file_map = serde_json::Map::new();
    for f in files_list {
        let rel = f
            .strip_prefix(dir)
            .unwrap_or(&f)
            .to_string_lossy()
            .replace('\\', "/");
        let raw = fs::read(&f)
            .map_err(|e| format!("failed to read `{}`: {}", f.display(), e))?;
        match String::from_utf8(raw) {
            Ok(content) => {
                file_map.insert(rel, serde_json::Value::String(content));
            }
            Err(e) => {
                let b64 = base64_encode_bytes(&e.into_bytes());
                file_map.insert(
                    rel,
                    serde_json::json!({
                        "encoding": "base64",
                        "data": b64,
                    }),
                );
            }
        }
    }
    let bundle = serde_json::json!({
        "name": name,
        "version": version,
        "digest": digest,
        "files": file_map,
    });
    let json = serde_json::to_string_pretty(&bundle).map_err(|e| e.to_string())?;
    Ok((digest, json))
}

/// Unpacks a Taut package JSON bundle (supporting UTF-8 and base64 binary assets) safely into `dest`
/// and verifies SHA-256 integrity (Fail-Closed).
pub fn unpack_package_json(
    json_bytes: &[u8],
    dest: &Path,
    expected_digest: Option<&str>,
) -> Result<String, String> {
    let val: serde_json::Value = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("invalid package bundle JSON: {}", e))?;
    let files = val
        .get("files")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "package bundle missing `files` map".to_string())?;
    let bundle_digest = val.get("digest").and_then(|v| v.as_str());

    let staging = dest.with_extension("staging");
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging)
        .map_err(|e| format!("failed to create staging dir `{}`: {}", staging.display(), e))?;
    for (rel, content_v) in files {
        if rel.is_empty()
            || rel.starts_with('/')
            || rel.starts_with('\\')
            || rel.contains("..")
            || rel.contains(':')
        {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("FAIL-CLOSED: unsafe package path `{}` rejected", rel));
        }
        let bytes: Vec<u8> = if let Some(content) = content_v.as_str() {
            content.as_bytes().to_vec()
        } else if let Some(obj) = content_v.as_object() {
            let enc = obj.get("encoding").and_then(|v| v.as_str()).unwrap_or("");
            let data = obj.get("data").and_then(|v| v.as_str()).unwrap_or("");
            if enc != "base64" {
                let _ = fs::remove_dir_all(&staging);
                return Err(format!("unsupported payload encoding `{}` for `{}`", enc, rel));
            }
            match base64_decode_str(data) {
                Ok(bs) => bs,
                Err(e) => {
                    let _ = fs::remove_dir_all(&staging);
                    return Err(format!("invalid base64 payload for `{}`: {}", rel, e));
                }
            }
        } else {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("invalid file payload for `{}`", rel));
        };
        let target = staging.join(rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&target, &bytes).map_err(|e| e.to_string())?;
    }
    let actual_digest = hash_package_dir(&staging)?;
    if let Some(exp) = expected_digest {
        if !exp.is_empty() && actual_digest != exp {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!(
                "FAIL-CLOSED: package SHA-256 mismatch (expected {}, got {})",
                exp, actual_digest
            ));
        }
    }
    if let Some(bd) = bundle_digest {
        if !bd.is_empty() && actual_digest != bd {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!(
                "FAIL-CLOSED: package bundle self-digest mismatch (expected {}, got {})",
                bd, actual_digest
            ));
        }
    }
    let _ = fs::remove_dir_all(dest);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::rename(&staging, dest)
        .map_err(|e| format!("failed to finalize unpacked package `{}`: {}", dest.display(), e))?;
    Ok(actual_digest)
}

pub(super) fn copy_tree_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    let rd = fs::read_dir(src).map_err(|e| e.to_string())?;
    for entry in rd.flatten() {
        let sp = entry.path();
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if name_s.starts_with('.') || name_s == "target" {
            continue;
        }
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_tree_recursive(&sp, &dp)?;
        } else if sp.is_file() {
            fs::copy(&sp, &dp).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub(super) fn base64_encode_bytes(input: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TBL[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 { TBL[((triple >> 6) & 0x3F) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TBL[(triple & 0x3F) as usize] as char } else { '=' });
    }
    out
}

pub(super) fn base64_decode_str(input: &str) -> Result<Vec<u8>, String> {
    let val_of = |c: u8| -> Result<u32, String> {
        match c {
            b'A'..=b'Z' => Ok((c - b'A') as u32),
            b'a'..=b'z' => Ok((c - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((c - b'0' + 52) as u32),
            b'+' => Ok(62),
            b'/' => Ok(63),
            other => Err(format!("invalid base64 byte 0x{:02x}", other)),
        }
    };
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.len() % 4 != 0 {
        return Err("base64 length must be a multiple of 4".into());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks(4) {
        let v0 = val_of(chunk[0])?;
        let v1 = val_of(chunk[1])?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        let v2 = if pad2 { 0 } else { val_of(chunk[2])? };
        let v3 = if pad3 { 0 } else { val_of(chunk[3])? };
        let triple = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((triple >> 16) & 0xFF) as u8);
        if !pad2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if !pad3 {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Builds zero-leak `git -c http.extraHeader=...` arguments for authenticated HTTPS clones
/// without ever embedding credentials in remote URLs or `.git/config`.
pub fn build_git_auth_args(git_url: &str, token: Option<&str>) -> Vec<String> {
    if !(git_url.starts_with("http://") || git_url.starts_with("https://")) {
        return Vec::new();
    }
    let Some(tok) = token.filter(|t| !t.trim().is_empty()) else {
        return Vec::new();
    };
    let hdr = if tok.contains(':') {
        format!(
            "http.extraHeader=Authorization: Basic {}",
            base64_encode_bytes(tok.as_bytes())
        )
    } else {
        format!("http.extraHeader=Authorization: Bearer {}", tok)
    };
    vec!["-c".to_string(), hdr]
}

/// Fetches direct AND transitive `git` / HTTP / local registry dependencies declared in `taut.toml`
/// into `$TAUT_CACHE_DIR` / `~/.taut/cache/{git,registry}/` with private auth, diamond conflict
/// detection, workspace `[patch]` overrides, and SHA-256 verification.
pub fn sync_all_dependencies(
    pkg_dir: &Path,
    default_registry: Option<&str>,
) -> Result<Vec<(String, PathBuf)>, String> {
    sync_dependencies_with_options(pkg_dir, default_registry, false)
}

/// Full transitive dependency sync with optional `offline` mode (uses cache/vendor without network).
pub fn sync_dependencies_with_options(
    pkg_dir: &Path,
    default_registry: Option<&str>,
    offline: bool,
) -> Result<Vec<(String, PathBuf)>, String> {
    let canon = fs::canonicalize(pkg_dir).unwrap_or_else(|_| pkg_dir.to_path_buf());
    let root_manifest = TautManifest::load_from_dir(&canon)?
        .ok_or_else(|| format!("no `taut.toml` found in `{}`", canon.display()))?;
    let ws_manifest = find_enclosing_workspace(&canon)?;

    let mut root_patches: BTreeMap<String, (PathBuf, DepSpec)> = BTreeMap::new();
    let mut root_registries: BTreeMap<String, RegistryConfig> = BTreeMap::new();
    if let Some(ws) = &ws_manifest {
        for (k, v) in &ws.patches {
            root_patches.insert(k.clone(), (ws.root_dir.clone(), v.clone()));
        }
        for (k, v) in &ws.registries {
            root_registries.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in &root_manifest.patches {
        root_patches.insert(k.clone(), (root_manifest.root_dir.clone(), v.clone()));
    }
    for (k, v) in &root_manifest.registries {
        root_registries.insert(k.clone(), v.clone());
    }

    let cache_root = taut_cache_root();
    let git_cache_root = cache_root.join("git");
    let reg_cache_root = cache_root.join("registry");

    let mut synced: Vec<(String, PathBuf)> = Vec::new();
    let mut synced_set: BTreeSet<String> = BTreeSet::new();
    // Track constraints & resolved versions across the full transitive dependency graph!
    let mut constraints: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut resolved_versions: BTreeMap<String, (String, PathBuf)> = BTreeMap::new();
    let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    let mut queue: std::collections::VecDeque<(String, PathBuf, TautManifest)> =
        std::collections::VecDeque::new();
    let root_label = if root_manifest.name.is_empty() {
        "root".to_string()
    } else {
        root_manifest.name.clone()
    };
    visited_dirs.insert(canon.clone());
    queue.push_back((root_label, canon, root_manifest));

    let env_reg = std::env::var("TAUT_REGISTRY").ok();
    let home_default = std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".taut").join("registry").to_string_lossy().to_string())
        .unwrap_or_else(|_| std::env::temp_dir().join("taut_registry").to_string_lossy().to_string());

    while let Some((requester_name, cur_dir, cur_manifest)) = queue.pop_front() {
        for (dep_name, raw_spec) in &cur_manifest.dependencies {
            let (effective_base, spec): (PathBuf, &DepSpec) =
                if let Some((pr, ps)) = root_patches.get(dep_name) {
                    (pr.clone(), ps)
                } else {
                    (cur_dir.clone(), raw_spec)
                };

            let dep_dest: PathBuf = if !spec.path.is_empty() {
                let d = effective_base.join(&spec.path);
                let dc = fs::canonicalize(&d).unwrap_or(d);
                if !dc.is_dir() {
                    return Err(format!(
                        "path dependency `{}` (requested by `{}`) not found at `{}`",
                        dep_name,
                        requester_name,
                        dc.display()
                    ));
                }
                dc
            } else if let Some(git_url) = &spec.git {
                fs::create_dir_all(&git_cache_root).map_err(|e| {
                    format!("failed to create cache dir `{}`: {}", git_cache_root.display(), e)
                })?;
                let rev_slug = sanitize_slug(spec.rev.as_deref().unwrap_or("HEAD"));
                let dest = git_cache_root.join(format!("{}-{}", dep_name, rev_slug));
                let local_vendor = effective_base.join(".taut").join("deps").join(dep_name);
                if local_vendor.is_dir() {
                    local_vendor
                } else if dest.is_dir() {
                    if synced_set.insert(dep_name.clone()) {
                        synced.push((dep_name.clone(), dest.clone()));
                    }
                    dest
                } else {
                    if offline {
                        return Err(format!(
                            "OFFLINE: git dependency `{}` (`{}`) is not cached or vendored",
                            dep_name, git_url
                        ));
                    }
                    let mut clone_cmd = std::process::Command::new("git");
                    clone_cmd.env("GIT_TERMINAL_PROMPT", "0");
                    let tok = resolve_auth_token(git_url, spec.auth_env.as_deref(), true);
                    for a in build_git_auth_args(git_url, tok.as_deref()) {
                        clone_cmd.arg(a);
                    }
                    clone_cmd.arg("clone");
                    if spec.rev.is_none() {
                        clone_cmd.args(["--depth", "1"]);
                    }
                    clone_cmd.args([git_url.as_str(), &dest.to_string_lossy()]);
                    let st = clone_cmd
                        .output()
                        .map_err(|e| format!("failed to invoke git clone for `{}`: {}", dep_name, e))?;
                    if !st.status.success() {
                        let _ = fs::remove_dir_all(&dest);
                        return Err(format!(
                            "git clone `{}` failed (for private repos configure SSH keys, `TAUT_GIT_TOKEN`, `auth_env`, or `taut pkg login`): {}",
                            git_url,
                            String::from_utf8_lossy(&st.stderr).trim()
                        ));
                    }
                    if let Some(rev) = &spec.rev {
                        let co = std::process::Command::new("git")
                            .current_dir(&dest)
                            .env("GIT_TERMINAL_PROMPT", "0")
                            .args(["checkout", rev])
                            .output()
                            .map_err(|e| format!("failed to invoke git checkout `{}`: {}", rev, e))?;
                        if !co.status.success() {
                            let _ = fs::remove_dir_all(&dest);
                            return Err(format!(
                                "git checkout `{}` for `{}` failed: {}",
                                rev,
                                dep_name,
                                String::from_utf8_lossy(&co.stderr).trim()
                            ));
                        }
                    }
                    if synced_set.insert(dep_name.clone()) {
                        synced.push((dep_name.clone(), dest.clone()));
                    }
                    dest
                }
            } else if let Some(ver_req) = &spec.version {
                constraints
                    .entry(dep_name.clone())
                    .or_default()
                    .push((requester_name.clone(), ver_req.clone()));

                // Fast check: if already resolved by another requester, verify SemVer compatibility!
                if let Some((prev_ver, prev_dir)) = resolved_versions.get(dep_name).cloned() {
                    if semver_matches(ver_req, &prev_ver) {
                        prev_dir
                    } else {
                        // Attempt re-resolution satisfying ALL collected constraints (or fail on diamond conflict)
                        let all_reqs = constraints.get(dep_name).cloned().unwrap_or_default();
                        let (reg_url, reg_auth_env) = resolve_registry_endpoint(
                            spec.registry.as_deref(),
                            &cur_manifest.registries,
                            &root_registries,
                            default_registry,
                            env_reg.as_deref(),
                            &home_default,
                        );
                        let effective_auth_env = spec.auth_env.as_deref().or(reg_auth_env.as_deref());
                        if offline {
                            let desc: Vec<String> = all_reqs
                                .iter()
                                .map(|(r, c)| format!("`{}` requires `{}`", r, c))
                                .collect();
                            return Err(format!(
                                "dependency version conflict for `{}` (resolved `{}`): {}",
                                dep_name,
                                prev_ver,
                                desc.join(", ")
                            ));
                        }
                        let (new_ver, new_dir) = fetch_registry_package(
                            dep_name,
                            &all_reqs,
                            &reg_url,
                            effective_auth_env,
                            &reg_cache_root,
                        )?;
                        resolved_versions.insert(dep_name.clone(), (new_ver, new_dir.clone()));
                        if let Some(slot) = synced.iter_mut().find(|(n, _)| n == dep_name) {
                            slot.1 = new_dir.clone();
                        } else if synced_set.insert(dep_name.clone()) {
                            synced.push((dep_name.clone(), new_dir.clone()));
                        }
                        new_dir
                    }
                } else {
                    let local_vendor = effective_base.join(".taut").join("deps").join(dep_name);
                    if local_vendor.is_dir() {
                        let v_str = TautManifest::load_from_dir(&local_vendor)
                            .ok()
                            .flatten()
                            .map(|m| m.version)
                            .filter(|v| !v.is_empty())
                            .unwrap_or_else(|| ver_req.clone());
                        resolved_versions.insert(dep_name.clone(), (v_str, local_vendor.clone()));
                        local_vendor
                    } else if offline {
                        let Some(cached) = resolve_dep_dir(&effective_base, dep_name, spec)
                            .filter(|p| p.is_dir())
                        else {
                            return Err(format!(
                                "OFFLINE: registry dependency `{}@{}` is not cached or vendored",
                                dep_name, ver_req
                            ));
                        };
                        let v_str = TautManifest::load_from_dir(&cached)
                            .ok()
                            .flatten()
                            .map(|m| m.version)
                            .filter(|v| !v.is_empty())
                            .unwrap_or_else(|| ver_req.clone());
                        resolved_versions.insert(dep_name.clone(), (v_str, cached.clone()));
                        if synced_set.insert(dep_name.clone()) {
                            synced.push((dep_name.clone(), cached.clone()));
                        }
                        cached
                    } else {
                        fs::create_dir_all(&reg_cache_root).map_err(|e| {
                            format!(
                                "failed to create cache dir `{}`: {}",
                                reg_cache_root.display(),
                                e
                            )
                        })?;
                        let (reg_url, reg_auth_env) = resolve_registry_endpoint(
                            spec.registry.as_deref(),
                            &cur_manifest.registries,
                            &root_registries,
                            default_registry,
                            env_reg.as_deref(),
                            &home_default,
                        );
                        let effective_auth_env = spec.auth_env.as_deref().or(reg_auth_env.as_deref());
                        let all_reqs = constraints.get(dep_name).cloned().unwrap_or_default();
                        let (resolved_ver, dest) = fetch_registry_package(
                            dep_name,
                            &all_reqs,
                            &reg_url,
                            effective_auth_env,
                            &reg_cache_root,
                        )?;
                        resolved_versions.insert(dep_name.clone(), (resolved_ver, dest.clone()));
                        if synced_set.insert(dep_name.clone()) {
                            synced.push((dep_name.clone(), dest.clone()));
                        }
                        dest
                    }
                }
            } else {
                continue;
            };

            let dep_canon = fs::canonicalize(&dep_dest).unwrap_or(dep_dest);
            if visited_dirs.insert(dep_canon.clone()) {
                if let Some(sub_manifest) = TautManifest::load_from_dir(&dep_canon)? {
                    queue.push_back((dep_name.clone(), dep_canon, sub_manifest));
                }
            }
        }
    }
    Ok(synced)
}

pub(super) fn resolve_registry_endpoint(
    spec_reg: Option<&str>,
    cur_registries: &BTreeMap<String, RegistryConfig>,
    root_registries: &BTreeMap<String, RegistryConfig>,
    default_registry: Option<&str>,
    env_reg: Option<&str>,
    home_default: &str,
) -> (String, Option<String>) {
    let raw = spec_reg
        .or(default_registry)
        .or(env_reg)
        .unwrap_or(home_default);
    if let Some(cfg) = root_registries.get(raw).or_else(|| cur_registries.get(raw)) {
        (cfg.url.clone(), cfg.auth_env.clone())
    } else {
        (raw.to_string(), None)
    }
}

pub(super) fn fetch_registry_package(
    dep_name: &str,
    all_reqs: &[(String, String)],
    reg: &str,
    auth_env: Option<&str>,
    reg_cache_root: &Path,
) -> Result<(String, PathBuf), String> {
    let matches_all = |ver: &str| all_reqs.iter().all(|(_, req)| semver_matches(req, ver));
    let format_conflict = || {
        let desc: Vec<String> = all_reqs
            .iter()
            .map(|(r, c)| format!("`{}` requires `{}`", r, c))
            .collect();
        if all_reqs.len() > 1 {
            format!(
                "dependency version conflict for `{}` in registry `{}`: no single version satisfies {}",
                dep_name,
                reg,
                desc.join(" and ")
            )
        } else {
            let req = all_reqs.first().map(|(_, c)| c.as_str()).unwrap_or("*");
            format!("package `{}@{}` not found in registry `{}`", dep_name, req, reg)
        }
    };

    if reg.starts_with("http://") || reg.starts_with("https://") {
        let base = reg.trim_end_matches('/');
        let token = resolve_auth_token(base, auth_env, false);
        let idx_url = format!("{}/index.json", base);
        let (code, idx_body) = http_request_with_auth("GET", &idx_url, None, None, token.as_deref())?;
        if code == 401 || code == 403 {
            return Err(format!(
                "authentication required (HTTP {}) for private registry `{}` (run `taut pkg login --registry {} --token <tok>` or set `TAUT_REGISTRY_TOKEN` / `auth_env`)",
                code, base, base
            ));
        }
        if code != 200 {
            return Err(format!("registry `{}` returned HTTP {} for index.json", base, code));
        }
        let entries: Vec<serde_json::Value> = serde_json::from_slice(&idx_body)
            .map_err(|e| format!("invalid registry index.json: {}", e))?;
        let matched = entries
            .into_iter()
            .filter(|e| {
                e.get("name").and_then(|v| v.as_str()) == Some(dep_name)
                    && e.get("version").and_then(|v| v.as_str()).is_some_and(matches_all)
            })
            .max_by(|a, b| {
                let va = a.get("version").and_then(|v| v.as_str()).unwrap_or("");
                let vb = b.get("version").and_then(|v| v.as_str()).unwrap_or("");
                compare_semver(va, vb)
            })
            .ok_or_else(format_conflict)?;
        let resolved_ver = matched
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or("0.0.0")
            .to_string();
        let expected_digest = matched.get("digest").and_then(|v| v.as_str());
        let dest = reg_cache_root.join(format!("{}-{}", dep_name, sanitize_slug(&resolved_ver)));
        let need_fetch = if dest.is_dir() {
            match (expected_digest, hash_package_dir(&dest).ok()) {
                (Some(exp), Some(cur)) if !exp.is_empty() => cur != exp,
                _ => false,
            }
        } else {
            true
        };
        if need_fetch {
            let pkg_url = format!("{}/packages/{}/{}", base, dep_name, resolved_ver);
            let (pcode, pbody) = http_request_with_auth("GET", &pkg_url, None, None, token.as_deref())?;
            if pcode == 401 || pcode == 403 {
                return Err(format!(
                    "authentication required (HTTP {}) to download `{}@{}` from `{}`",
                    pcode, dep_name, resolved_ver, base
                ));
            }
            if pcode != 200 {
                return Err(format!(
                    "registry `{}` returned HTTP {} for `{}@{}`",
                    base, pcode, dep_name, resolved_ver
                ));
            }
            unpack_package_json(&pbody, &dest, expected_digest)?;
        }
        Ok((resolved_ver, dest))
    } else {
        let reg_dir = PathBuf::from(reg);
        let idx_path = reg_dir.join("index.json");
        let idx_src = fs::read_to_string(&idx_path).map_err(|e| {
            format!("failed to read registry index `{}`: {}", idx_path.display(), e)
        })?;
        let entries: Vec<serde_json::Value> = serde_json::from_str(&idx_src)
            .map_err(|e| format!("invalid registry index `{}`: {}", idx_path.display(), e))?;
        let matched = entries
            .into_iter()
            .filter(|e| {
                e.get("name").and_then(|v| v.as_str()) == Some(dep_name)
                    && e.get("version").and_then(|v| v.as_str()).is_some_and(matches_all)
            })
            .max_by(|a, b| {
                let va = a.get("version").and_then(|v| v.as_str()).unwrap_or("");
                let vb = b.get("version").and_then(|v| v.as_str()).unwrap_or("");
                compare_semver(va, vb)
            })
            .ok_or_else(format_conflict)?;
        let resolved_ver = matched
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or("0.0.0")
            .to_string();
        let expected_digest = matched.get("digest").and_then(|v| v.as_str());
        let src_pkg = reg_dir.join("packages").join(dep_name).join(&resolved_ver);
        let dest = reg_cache_root.join(format!("{}-{}", dep_name, sanitize_slug(&resolved_ver)));
        if !dest.is_dir() {
            copy_tree_recursive(&src_pkg, &dest)?;
        }
        if let Some(exp) = expected_digest {
            if exp.len() == 64 {
                let actual = hash_package_dir(&dest)?;
                if actual != exp {
                    let _ = fs::remove_dir_all(&dest);
                    return Err(format!(
                        "FAIL-CLOSED: local registry SHA-256 mismatch for `{}@{}` (expected {}, got {})",
                        dep_name, resolved_ver, exp, actual
                    ));
                }
            }
        }
        Ok((resolved_ver, dest))
    }
}

/// Copies the full resolved transitive dependency tree into `<pkg_dir>/.taut/deps/<name>`
/// for deterministic air-gapped / private CI builds.
pub fn vendor_dependencies(
    pkg_dir: &Path,
    default_registry: Option<&str>,
) -> Result<Vec<(String, PathBuf)>, String> {
    let synced = sync_dependencies_with_options(pkg_dir, default_registry, false)?;
    let vendor_root = pkg_dir.join(".taut").join("deps");
    fs::create_dir_all(&vendor_root)
        .map_err(|e| format!("failed to create vendor dir `{}`: {}", vendor_root.display(), e))?;
    let mut vendored = Vec::new();
    for (dep_name, src_dir) in synced {
        let dst = vendor_root.join(&dep_name);
        if dst != src_dir {
            let _ = fs::remove_dir_all(&dst);
            copy_tree_recursive(&src_dir, &dst)?;
        }
        vendored.push((dep_name, dst));
    }
    Ok(vendored)
}

/// Fetches remote `git` dependencies declared in `taut.toml` into `~/.taut/cache/git/`
/// (compatible wrapper around `sync_all_dependencies`).
pub fn sync_git_dependencies(pkg_dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    sync_all_dependencies(pkg_dir, None)
}
