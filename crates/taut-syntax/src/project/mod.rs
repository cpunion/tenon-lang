use crate::ast::*;
use crate::parser::parse_with_file_id;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub(super) const MAX_PARSED_AST_CACHE_ENTRIES: usize = 1024;

pub(super) fn parse_with_file_id_cached(src: &str, file_id: u32) -> Result<Program, crate::ParseError> {
    static AST_CACHE: OnceLock<Mutex<HashMap<(u32, [u8; 32]), Program>>> = OnceLock::new();
    let mut hasher = Sha256::new();
    hasher.update(src.as_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    let key = (file_id, digest);
    let cache = AST_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
    }
    let parsed = parse_with_file_id(src, file_id)?;
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= MAX_PARSED_AST_CACHE_ENTRIES {
            guard.clear();
        }
        guard.insert(key, parsed.clone());
    }
    Ok(parsed)
}

/// Compilation mode controlling test file (`*_test.taut`) & `test fn` inclusion (Loom-aligned).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadMode {
    /// Production build/run/check: excludes `*_test.taut` files and strips `test fn` items.
    Production,
    /// Test execution: includes `*_test.taut` and `test fn` items for the root package only;
    /// all imported dependency packages are still loaded strictly in `Production` mode.
    Test,
}

#[derive(Debug, Clone, Default)]
pub struct RegistryConfig {
    pub url: String,
    pub auth_env: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct DepSpec {
    pub path: String,
    pub git: Option<String>,
    pub rev: Option<String>,
    pub version: Option<String>,
    pub registry: Option<String>,
    /// Optional environment variable name holding a private Git/HTTP bearer/basic token.
    /// Credentials are NEVER stored in `taut.toml` or `taut.lock`.
    pub auth_env: Option<String>,
    pub configuration: BTreeMap<String, String>,
}

/// Parsed `taut.toml` module manifest (Loom-style minimal TOML without external crates).
#[derive(Debug, Clone, Default)]
pub struct TautManifest {
    pub name: String,
    pub version: String,
    pub root_dir: PathBuf,
    /// When true (`private = true` or `publish = false`), refuses accidental publish to public registries.
    pub private: bool,
    /// Optional allow-list of named registries permitted to receive publishes of this package.
    pub publish_registries: Vec<String>,
    /// Optional extra relative file paths to bundle during `taut pkg publish`.
    pub include: Vec<String>,
    pub dependencies: BTreeMap<String, DepSpec>,
    /// Named private/public registries declared under `[registries.<name>]`.
    pub registries: BTreeMap<String, RegistryConfig>,
    /// Monorepo workspace member directories declared under `[workspace] members = [...]`.
    pub workspace_members: Vec<String>,
    /// Root/workspace-scoped dependency overrides declared under `[patch.<dep_name>]`.
    pub patches: BTreeMap<String, DepSpec>,
    pub configuration: BTreeMap<String, String>,
}

impl TautManifest {
    pub fn parse(src: &str, root_dir: PathBuf) -> Result<Self, String> {
        let mut manifest = TautManifest {
            root_dir,
            ..Default::default()
        };
        enum Section {
            Root,
            Module,
            Workspace,
            Configuration,
            Registry(String),
            Dep(String),
            DepConfig(String),
            Patch(String),
        }
        let mut sec = Section::Root;
        let mut raw_lines: Vec<(usize, String)> = Vec::new();
        let mut pending_key_val: Option<(usize, String)> = None;
        for (idx, raw_line) in src.lines().enumerate() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if let Some((start_idx, mut acc)) = pending_key_val.take() {
                acc.push(' ');
                acc.push_str(line);
                if acc.contains(']') {
                    raw_lines.push((start_idx, acc));
                } else {
                    pending_key_val = Some((start_idx, acc));
                }
                continue;
            }
            if !line.starts_with('[') && line.contains('=') && line.contains('[') && !line.contains(']') {
                pending_key_val = Some((idx, line.to_string()));
                continue;
            }
            raw_lines.push((idx, line.to_string()));
        }
        if let Some((start_idx, acc)) = pending_key_val {
            raw_lines.push((start_idx, acc));
        }
        for (idx, line_owned) in raw_lines {
            let line = line_owned.as_str();
            if line.starts_with('[') && line.ends_with(']') {
                let header = line[1..line.len() - 1].trim();
                if header == "module" || header == "package" {
                    sec = Section::Module;
                } else if header == "workspace" {
                    sec = Section::Workspace;
                } else if header == "configuration" || header == "config" {
                    sec = Section::Configuration;
                } else if let Some(reg_name) = header.strip_prefix("registries.") {
                    sec = Section::Registry(reg_name.trim().to_string());
                } else if let Some(patch_dep) = header.strip_prefix("patch.") {
                    sec = Section::Patch(patch_dep.trim().to_string());
                } else if let Some(rest) = header.strip_prefix("dependencies.") {
                    if let Some(dep_name) = rest.strip_suffix(".configuration") {
                        sec = Section::DepConfig(dep_name.trim().to_string());
                    } else if let Some(dep_name) = rest.strip_suffix(".config") {
                        sec = Section::DepConfig(dep_name.trim().to_string());
                    } else {
                        sec = Section::Dep(rest.trim().to_string());
                    }
                } else {
                    sec = Section::Root;
                }
                continue;
            }
            let Some((k, v_raw)) = line.split_once('=') else {
                return Err(format!("taut.toml:{}: expected `key = value`", idx + 1));
            };
            let key = k.trim();
            let v_trimmed = v_raw.trim();
            let val = unquote_toml_str(v_trimmed);
            match &sec {
                Section::Module => match key {
                    "name" => manifest.name = val,
                    "version" => manifest.version = val,
                    "private" => manifest.private = val == "true",
                    "publish" => {
                        if val == "false" {
                            manifest.private = true;
                        } else if v_trimmed.starts_with('[') {
                            manifest.publish_registries = parse_toml_str_array(v_trimmed);
                        }
                    }
                    "publish_registries" => {
                        manifest.publish_registries = parse_toml_str_array(v_trimmed);
                    }
                    "include" => {
                        manifest.include = parse_toml_str_array(v_trimmed);
                    }
                    _ => {}
                },
                Section::Workspace => {
                    if key == "members" {
                        manifest.workspace_members = parse_toml_str_array(v_trimmed);
                    }
                }
                Section::Registry(rname) => {
                    let entry = manifest.registries.entry(rname.clone()).or_default();
                    match key {
                        "url" | "index" => entry.url = val,
                        "auth_env" => entry.auth_env = Some(val),
                        _ => {}
                    }
                }
                Section::Configuration => {
                    manifest.configuration.insert(key.to_string(), val);
                }
                Section::Dep(dep) => {
                    let entry = manifest.dependencies.entry(dep.clone()).or_default();
                    match key {
                        "path" => entry.path = val,
                        "git" => entry.git = Some(val),
                        "rev" | "tag" | "branch" => entry.rev = Some(val),
                        "version" => entry.version = Some(val),
                        "registry" => entry.registry = Some(val),
                        "auth_env" => entry.auth_env = Some(val),
                        _ => {}
                    }
                }
                Section::Patch(dep) => {
                    let entry = manifest.patches.entry(dep.clone()).or_default();
                    match key {
                        "path" => entry.path = val,
                        "git" => entry.git = Some(val),
                        "rev" | "tag" | "branch" => entry.rev = Some(val),
                        "version" => entry.version = Some(val),
                        "registry" => entry.registry = Some(val),
                        "auth_env" => entry.auth_env = Some(val),
                        _ => {}
                    }
                }
                Section::DepConfig(dep) => {
                    let entry = manifest.dependencies.entry(dep.clone()).or_default();
                    entry.configuration.insert(key.to_string(), val);
                }
                Section::Root => {
                    if key == "name" && manifest.name.is_empty() {
                        manifest.name = val;
                    }
                }
            }
        }
        Ok(manifest)
    }

    pub fn load_from_dir(dir: &Path) -> Result<Option<Self>, String> {
        let toml_path = dir.join("taut.toml");
        if !toml_path.is_file() {
            return Ok(None);
        }
        let src = fs::read_to_string(&toml_path)
            .map_err(|e| format!("failed to read `{}`: {}", toml_path.display(), e))?;
        let canon_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        Ok(Some(Self::parse(&src, canon_dir)?))
    }

    /// Resolves a named registry alias (from `[registries.<alias>]`) or returns the raw URL/path.
    pub fn resolve_registry<'a>(&'a self, name_or_url: &'a str) -> (&'a str, Option<&'a str>) {
        if let Some(cfg) = self.registries.get(name_or_url) {
            (&cfg.url, cfg.auth_env.as_deref())
        } else {
            (name_or_url, None)
        }
    }
}

pub(super) fn parse_toml_str_array(raw: &str) -> Vec<String> {
    let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
    inner
        .split(',')
        .map(|s| unquote_toml_str(s.trim()))
        .filter(|s| !s.is_empty())
        .collect()
}

/// Walk upward from `start` to find an enclosing workspace manifest (`[workspace] members = [...]`).
pub fn find_enclosing_workspace(start: &Path) -> Result<Option<TautManifest>, String> {
    let base = if start.is_file() {
        start.parent().unwrap_or_else(|| Path::new("."))
    } else {
        start
    };
    let mut cur = fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf());
    for _ in 0..16 {
        if let Some(m) = TautManifest::load_from_dir(&cur)? {
            if !m.workspace_members.is_empty() || !m.patches.is_empty() {
                return Ok(Some(m));
            }
        }
        if !cur.pop() {
            break;
        }
    }
    Ok(None)
}

/// Resolve all member package directories declared in the enclosing `[workspace] members = [...]`
/// manifest (supports exact relative paths as well as `dir/*` wildcard suffixes).
pub fn resolve_workspace_member_dirs(start: &Path) -> Result<Vec<PathBuf>, String> {
    let ws = find_enclosing_workspace(start)?.ok_or_else(|| {
        format!(
            "no `[workspace]` manifest with `members` found enclosing `{}`",
            start.display()
        )
    })?;
    if ws.workspace_members.is_empty() {
        return Err(format!(
            "workspace manifest `{}` declares no `members`",
            ws.root_dir.join("taut.toml").display()
        ));
    }
    let mut out = Vec::new();
    for pat in &ws.workspace_members {
        if let Some(prefix) = pat.strip_suffix("/*") {
            let parent = ws.root_dir.join(prefix);
            let mut subdirs: Vec<PathBuf> = fs::read_dir(&parent)
                .map_err(|e| format!("failed to read workspace glob `{}`: {}", parent.display(), e))?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && p.join("taut.toml").is_file())
                .collect();
            subdirs.sort();
            for d in subdirs {
                let canon = fs::canonicalize(&d).unwrap_or(d);
                if !out.contains(&canon) {
                    out.push(canon);
                }
            }
        } else {
            let mdir = ws.root_dir.join(pat);
            if !mdir.is_dir() {
                return Err(format!(
                    "workspace member `{}` does not exist (`{}`)",
                    pat,
                    mdir.display()
                ));
            }
            let canon = fs::canonicalize(&mdir).unwrap_or(mdir);
            if !out.contains(&canon) {
                out.push(canon);
            }
        }
    }
    Ok(out)
}

pub(super) fn strip_toml_comment(line: &str) -> &str {
    let mut in_str = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_str {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_str = !in_str;
            continue;
        }
        if ch == '#' && !in_str {
            return &line[..i];
        }
    }
    line
}

pub(super) fn unquote_toml_str(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
            .replace("\\n", "\n")
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

/// Walk upward from `start` to find the nearest enclosing `taut.toml` module manifest.
pub fn find_enclosing_manifest(start: &Path) -> Result<Option<TautManifest>, String> {
    let base = if start.is_file() {
        start.parent().unwrap_or_else(|| Path::new("."))
    } else {
        start
    };
    let mut cur = fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf());
    for _ in 0..16 {
        if let Some(m) = TautManifest::load_from_dir(&cur)? {
            // Skip pure workspace-root manifests (`[workspace]` without `[package] name`):
            // those are resolved by `find_enclosing_workspace` and must NOT turn unrelated
            // standalone `.taut` files (e.g. `examples/*.taut`) into directory packages!
            if m.name.is_empty() && !m.workspace_members.is_empty() {
                if !cur.pop() {
                    break;
                }
                continue;
            }
            return Ok(Some(m));
        }
        if !cur.pop() {
            break;
        }
    }
    Ok(None)
}

pub fn is_test_source_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with("_test.taut") || n.ends_with("_test.taut.md"))
}

pub(super) fn is_package_source_file(path: &Path) -> bool {
    path.is_file()
        && (path.extension().and_then(|e| e.to_str()) == Some("taut")
            || crate::literate::is_literate_module_path(path))
}

/// Discover all Taut package directories recursively under `root`, stopping at nested
/// `taut.toml` module boundaries (and ignoring `.git`, `target`, `node_modules`, hidden dirs),
/// matching Loom's `test_packages` discovery model.
pub fn discover_test_packages(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    discover_packages_rec(root, true, &mut out)?;
    out.sort();
    Ok(out)
}

pub(super) fn discover_packages_rec(dir: &Path, is_root: bool, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if !dir.is_dir() {
        if dir.is_file()
            && (dir.extension().and_then(|e| e.to_str()) == Some("taut")
                || crate::literate::is_markdown_path(dir))
        {
            out.push(dir.to_path_buf());
        }
        return Ok(());
    }
    if !is_root && dir.join("taut.toml").is_file() {
        // Nested module boundary: still discover packages inside it only when explicitly requested
        // or treat it as its own root boundary.
        return Ok(());
    }
    let mut has_tn = false;
    let mut subdirs = Vec::new();
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to list `{}`: {}", dir.display(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name == "node_modules" {
            continue;
        }
        if is_package_source_file(&path) {
            has_tn = true;
        } else if path.is_dir() {
            subdirs.push(path);
        }
    }
    if has_tn {
        out.push(dir.to_path_buf());
    }
    subdirs.sort();
    for sub in subdirs {
        discover_packages_rec(&sub, false, out)?;
    }
    Ok(())
}

/// Export table for a loaded package/module.
#[derive(Debug, Clone, Default)]
pub(super) struct PackageExports {
    #[allow(dead_code)]
    pub(super) package_id: u32,
    /// All package IDs whose files belong to this logical package (includes preloaded sibling files).
    pub(super) included_pkgs: BTreeSet<u32>,
    pub(super) stem: String,
    /// Publicly exported symbol name -> actual lowered/resolved symbol name in merged `Program`.
    pub(super) pub_symbols: BTreeMap<String, String>,
    /// Publicly exported symbol name -> defining package ID(s) for strict visibility checking.
    pub(super) pub_symbol_pkgs: BTreeMap<String, BTreeSet<u32>>,
    /// All top-level symbol names defined in this package (pub + private) for clearer diagnostics.
    pub(super) all_symbols: BTreeSet<String>,
    /// Publicly exported attribute short name -> canonical resolved attribute ID
    /// (e.g. `"get" -> "std.web.app.get"` or `"kernel" -> "gpu.kernel"`).
    pub(super) pub_attrs: BTreeMap<String, String>,
    /// All attribute short names declared in this package (pub + private) for `E0105` privacy checks.
    pub(super) all_attrs: BTreeSet<String>,
}

impl PackageExports {
    pub(super) fn included_pkgs_vec(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.included_pkgs.iter().copied().collect();
        if out.is_empty() && self.package_id != 0 {
            out.push(self.package_id);
        }
        out
    }

    pub(super) fn pkgs_for_symbol(&self, sym: &str) -> Vec<u32> {
        if let Some(ps) = self.pub_symbol_pkgs.get(sym) {
            if !ps.is_empty() {
                return ps.iter().copied().collect();
            }
        }
        self.included_pkgs_vec()
    }
}

/// Per-file namespace bindings created by its `import` statements.
#[derive(Debug, Clone, Default)]
pub(super) struct LocalBindings {
    /// Namespace alias (e.g. `math` from `import demo.math` or `m` from `import demo.math as m`)
    /// -> `(stem, pub_symbol_map, all_symbols)`
    pub(super) namespaces: BTreeMap<String, PackageExports>,
    /// Direct unqualified symbol aliases (from `import pkg.{A as B}` or collision-mangled imports):
    /// local_name -> (target_name, allowed_pkg_ids; empty = same-package collision rename)
    pub(super) direct_aliases: BTreeMap<String, (String, Vec<u32>)>,
    /// Direct unqualified attributes visible in this file (from same package, `import pkg.*`,
    /// `import pkg.{attr}`, or `import pkg.{attr as local}`): local_name -> canonical_attr_id.
    pub(super) direct_attrs: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PackageKey {
    Dir(PathBuf),
    File(PathBuf),
}

pub(super) struct ProjectLoader {
    pub(super) visited: BTreeMap<PackageKey, PackageExports>,
    /// Per-file pre-indexed exports populated in Phase 1b so transitive imports back into an
    /// already-parsed sibling file of an in-progress directory package (e.g. `std/nn/gpu.taut`
    /// imported from `std/gpu/tensor.taut` while `std/nn/` is loading) still resolve cleanly!
    pub(super) file_exports: BTreeMap<PathBuf, PackageExports>,
    pub(super) loading: BTreeSet<PackageKey>,
    pub(super) loaded_files: BTreeSet<PathBuf>,
    pub(super) source_files: Vec<String>,
    pub(super) file_packages: Vec<u32>,
    pub(super) test_file_ids: Vec<u32>,
    pub(super) file_visibility: Vec<FileVisibility>,
    pub(super) next_package_id: u32,
    /// Tracks already-claimed global function overload signatures in `out_items` so distinct
    /// packages defining identical `(fn_name, erased_param_sig)` don't collide at codegen time,
    /// while intra-package and complementary cross-package overloads (e.g. `abs(Int)` + `abs(Float)`)
    /// merge cleanly without mangling!
    pub(super) global_fn_sigs: BTreeMap<String, BTreeSet<String>>,
    pub(super) global_const_names: BTreeSet<String>,
    pub(super) global_type_aliases: BTreeMap<String, TypeAliasDecl>,
    pub(super) global_type_alias_names: BTreeSet<String>,
    pub(super) out_items: Vec<Item>,
    pub(super) build_config: BTreeMap<String, String>,
    pub(super) file_overlays: BTreeMap<PathBuf, String>,
    /// Root & workspace-level `[patch.<dep>]` overrides (applied transitively across all deps).
    pub(super) root_patches: BTreeMap<String, (PathBuf, DepSpec)>,
    /// Workspace member name -> directory map (for zero-config monorepo imports).
    pub(super) workspace_members_map: BTreeMap<String, PathBuf>,
    /// Diagnostics collected during module-qualified attribute resolution (`E0216` / `E0105`).
    pub(super) attr_diagnostics: Vec<ComptimeDiagnostic>,
}

/// Load a `.taut` file OR a Taut package directory in `Production` or `Test` mode, resolving all
/// legacy string imports, Go-style dotted imports (`import pkg.subpkg [as alias]`),
/// wildcard imports (`import pkg.subpkg.*`), and selective imports (`import pkg.subpkg.{A, B as C}`),
/// then running `@cfg`, `comptime` + macros, and `@derive(...)`.
pub fn load_package(entry: &Path, mode: LoadMode) -> Result<Program, String> {
    load_package_with_config(entry, mode, &BTreeMap::new())
}

pub fn load_package_with_config(
    entry: &Path,
    mode: LoadMode,
    extra_config: &BTreeMap<String, String>,
) -> Result<Program, String> {
    load_package_with_overlays(entry, mode, extra_config, &BTreeMap::new())
}

pub fn load_package_with_overlays(
    entry: &Path,
    mode: LoadMode,
    extra_config: &BTreeMap<String, String>,
    overlays: &BTreeMap<PathBuf, String>,
) -> Result<Program, String> {
    let manifest = find_enclosing_manifest(entry)?;
    let ws_manifest = find_enclosing_workspace(entry)?;
    let mut build_config = manifest
        .as_ref()
        .map(|m| m.configuration.clone())
        .unwrap_or_default();
    for (k, v) in extra_config {
        build_config.insert(k.clone(), v.clone());
    }
    let mut root_patches: BTreeMap<String, (PathBuf, DepSpec)> = BTreeMap::new();
    let mut workspace_members_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Some(ws) = &ws_manifest {
        for (dep, spec) in &ws.patches {
            root_patches.insert(dep.clone(), (ws.root_dir.clone(), spec.clone()));
        }
        for mem in &ws.workspace_members {
            let mdir = ws.root_dir.join(mem);
            if let Ok(Some(mm)) = TautManifest::load_from_dir(&mdir) {
                if !mm.name.is_empty() {
                    workspace_members_map.insert(mm.name.clone(), mm.root_dir);
                }
            }
        }
    }
    if let Some(m) = &manifest {
        for (dep, spec) in &m.patches {
            root_patches.insert(dep.clone(), (m.root_dir.clone(), spec.clone()));
        }
    }
    let mut canon_overlays = BTreeMap::new();
    for (p, text) in overlays {
        let cp = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        canon_overlays.insert(cp, text.clone());
    }

    let mut loader = ProjectLoader {
        visited: BTreeMap::new(),
        file_exports: BTreeMap::new(),
        loading: BTreeSet::new(),
        loaded_files: BTreeSet::new(),
        source_files: vec!["<inline>".to_string()],
        file_packages: vec![0],
        test_file_ids: Vec::new(),
        file_visibility: vec![FileVisibility::default()],
        next_package_id: 1,
        global_fn_sigs: BTreeMap::new(),
        global_const_names: BTreeSet::new(),
        global_type_aliases: BTreeMap::new(),
        global_type_alias_names: BTreeSet::new(),
        out_items: Vec::new(),
        build_config,
        file_overlays: canon_overlays,
        root_patches,
        workspace_members_map,
        attr_diagnostics: Vec::new(),
    };

    if entry.is_dir() {
        let canon = fs::canonicalize(entry).unwrap_or_else(|_| entry.to_path_buf());
        loader.load_dir_package(&canon, mode, manifest.as_ref(), true)?;
    } else {
        let canon = fs::canonicalize(entry).unwrap_or_else(|_| entry.to_path_buf());
        let parent = canon.parent().unwrap_or_else(|| Path::new("."));
        // If this file sits inside a `taut.toml`-governed package directory (or is a `*_test.taut`
        // file in a directory with sibling production `.taut` files), load the whole package directory
        // so sibling files share private declarations (Loom directory-as-package semantics!).
        let has_manifest_in_parent = manifest.is_some();
        let is_test_entry = mode == LoadMode::Test && is_test_source_file(&canon);
        let is_standalone_md =
            crate::literate::is_markdown_path(&canon) && !crate::literate::is_literate_module_path(&canon);
        if !is_standalone_md && (has_manifest_in_parent || is_test_entry) {
            let parent_canon = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            loader.load_dir_package(&parent_canon, mode, manifest.as_ref(), true)?;
        } else {
            loader.load_single_file(&canon, mode, manifest.as_ref(), true)?;
        }
    }

    let mut prog = Program {
        items: loader.out_items,
        source_files: loader.source_files,
        file_packages: loader.file_packages,
        test_file_ids: loader.test_file_ids,
        file_visibility: loader.file_visibility,
        build_config: loader.build_config,
        comptime_items: Vec::new(),
        comptime_diagnostics: loader.attr_diagnostics,
        comptime_artifacts: BTreeMap::new(),
    };
    crate::eval_cfg_attrs(&mut prog);
    crate::comptime::expand_comptime_and_macros(&mut prog)?;
    crate::expand_derives(&mut prog);
    Ok(prog)
}

pub(super) enum ResolvedImportTarget {
    Dir(PathBuf),
    File(PathBuf),
    /// Dotted import where the last segment is an exported item inside the resolved package
    /// (e.g. `import std.text.contains` or `import codec.parser.answer`).
    ItemInDir { dir: PathBuf, item: String },
    ItemInFile { file: PathBuf, item: String },
}

pub(super) fn canonical_attr_id(a: &AttrDecl, file_path: &Path, manifest: Option<&TautManifest>) -> String {
    for ma in &a.attrs {
        if ma.name == "builtin_attr" {
            if let Some(arg) = ma.args.first() {
                if let ExprKind::Str(s) = &arg.value.kind {
                    return s.clone();
                }
            }
        }
    }
    if a.name.contains('.') {
        return a.name.clone();
    }
    let rel_dotted = |base: &Path, fp: &Path| -> Option<String> {
        let rel = fp.strip_prefix(base).ok()?;
        let s = rel.to_string_lossy().replace('\\', "/");
        let s = s
            .strip_suffix(".taut.md")
            .or_else(|| s.strip_suffix(".taut"))
            .unwrap_or(&s);
        let dotted = s.replace('/', ".");
        if dotted.is_empty() {
            None
        } else {
            Some(dotted)
        }
    };
    if let Some(std_root) = find_std_root(file_path) {
        let std_canon = fs::canonicalize(&std_root).unwrap_or(std_root);
        if let Some(d) = rel_dotted(&std_canon, file_path) {
            return format!("std.{}.{}", d, a.name);
        }
    }
    if let Some(m) = manifest {
        if !m.name.is_empty() {
            let m_canon = fs::canonicalize(&m.root_dir).unwrap_or_else(|_| m.root_dir.clone());
            if let Some(d) = rel_dotted(&m_canon, file_path) {
                return format!("{}.{}.{}", m.name, d, a.name);
            }
        }
    }
    let stem = source_file_stem(file_path);
    if !stem.is_empty() {
        format!("{}.{}", stem, a.name)
    } else {
        a.name.clone()
    }
}

pub(super) fn source_file_stem(path: &Path) -> String {
    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
        if let Some(base) = name.strip_suffix(".taut.md") {
            return base.to_string();
        }
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string()
}


mod loader;
mod pkg_ops;
mod rewrite;

pub use pkg_ops::*;
use loader::*;
use rewrite::*;
