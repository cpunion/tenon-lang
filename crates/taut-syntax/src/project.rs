use crate::ast::*;
use crate::parser::parse_with_file_id;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const MAX_PARSED_AST_CACHE_ENTRIES: usize = 1024;

fn parse_with_file_id_cached(src: &str, file_id: u32) -> Result<Program, crate::ParseError> {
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

fn parse_toml_str_array(raw: &str) -> Vec<String> {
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

fn strip_toml_comment(line: &str) -> &str {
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

fn unquote_toml_str(s: &str) -> String {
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

fn is_package_source_file(path: &Path) -> bool {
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

fn discover_packages_rec(dir: &Path, is_root: bool, out: &mut Vec<PathBuf>) -> Result<(), String> {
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
struct PackageExports {
    #[allow(dead_code)]
    package_id: u32,
    /// All package IDs whose files belong to this logical package (includes preloaded sibling files).
    included_pkgs: BTreeSet<u32>,
    stem: String,
    /// Publicly exported symbol name -> actual lowered/resolved symbol name in merged `Program`.
    pub_symbols: BTreeMap<String, String>,
    /// Publicly exported symbol name -> defining package ID(s) for strict visibility checking.
    pub_symbol_pkgs: BTreeMap<String, BTreeSet<u32>>,
    /// All top-level symbol names defined in this package (pub + private) for clearer diagnostics.
    all_symbols: BTreeSet<String>,
    /// Publicly exported attribute short name -> canonical resolved attribute ID
    /// (e.g. `"get" -> "std.web.app.get"` or `"kernel" -> "gpu.kernel"`).
    pub_attrs: BTreeMap<String, String>,
    /// All attribute short names declared in this package (pub + private) for `E0105` privacy checks.
    all_attrs: BTreeSet<String>,
}

impl PackageExports {
    fn included_pkgs_vec(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.included_pkgs.iter().copied().collect();
        if out.is_empty() && self.package_id != 0 {
            out.push(self.package_id);
        }
        out
    }

    fn pkgs_for_symbol(&self, sym: &str) -> Vec<u32> {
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
struct LocalBindings {
    /// Namespace alias (e.g. `math` from `import demo.math` or `m` from `import demo.math as m`)
    /// -> `(stem, pub_symbol_map, all_symbols)`
    namespaces: BTreeMap<String, PackageExports>,
    /// Direct unqualified symbol aliases (from `import pkg.{A as B}` or collision-mangled imports):
    /// local_name -> (target_name, allowed_pkg_ids; empty = same-package collision rename)
    direct_aliases: BTreeMap<String, (String, Vec<u32>)>,
    /// Direct unqualified attributes visible in this file (from same package, `import pkg.*`,
    /// `import pkg.{attr}`, or `import pkg.{attr as local}`): local_name -> canonical_attr_id.
    direct_attrs: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum PackageKey {
    Dir(PathBuf),
    File(PathBuf),
}

struct ProjectLoader {
    visited: BTreeMap<PackageKey, PackageExports>,
    /// Per-file pre-indexed exports populated in Phase 1b so transitive imports back into an
    /// already-parsed sibling file of an in-progress directory package (e.g. `std/nn/gpu.taut`
    /// imported from `std/gpu/tensor.taut` while `std/nn/` is loading) still resolve cleanly!
    file_exports: BTreeMap<PathBuf, PackageExports>,
    loading: BTreeSet<PackageKey>,
    loaded_files: BTreeSet<PathBuf>,
    source_files: Vec<String>,
    file_packages: Vec<u32>,
    test_file_ids: Vec<u32>,
    file_visibility: Vec<FileVisibility>,
    next_package_id: u32,
    /// Tracks already-claimed global function overload signatures in `out_items` so distinct
    /// packages defining identical `(fn_name, erased_param_sig)` don't collide at codegen time,
    /// while intra-package and complementary cross-package overloads (e.g. `abs(Int)` + `abs(Float)`)
    /// merge cleanly without mangling!
    global_fn_sigs: BTreeMap<String, BTreeSet<String>>,
    global_const_names: BTreeSet<String>,
    global_type_aliases: BTreeMap<String, TypeAliasDecl>,
    global_type_alias_names: BTreeSet<String>,
    out_items: Vec<Item>,
    build_config: BTreeMap<String, String>,
    file_overlays: BTreeMap<PathBuf, String>,
    /// Root & workspace-level `[patch.<dep>]` overrides (applied transitively across all deps).
    root_patches: BTreeMap<String, (PathBuf, DepSpec)>,
    /// Workspace member name -> directory map (for zero-config monorepo imports).
    workspace_members_map: BTreeMap<String, PathBuf>,
    /// Diagnostics collected during module-qualified attribute resolution (`E0216` / `E0105`).
    attr_diagnostics: Vec<ComptimeDiagnostic>,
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

enum ResolvedImportTarget {
    Dir(PathBuf),
    File(PathBuf),
    /// Dotted import where the last segment is an exported item inside the resolved package
    /// (e.g. `import std.text.contains` or `import codec.parser.answer`).
    ItemInDir { dir: PathBuf, item: String },
    ItemInFile { file: PathBuf, item: String },
}

fn canonical_attr_id(a: &AttrDecl, file_path: &Path, manifest: Option<&TautManifest>) -> String {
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

fn source_file_stem(path: &Path) -> String {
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

impl ProjectLoader {
    fn alloc_package_id(&mut self) -> u32 {
        let id = self.next_package_id;
        self.next_package_id += 1;
        id
    }

    fn load_dir_package(
        &mut self,
        dir: &Path,
        mode: LoadMode,
        manifest: Option<&TautManifest>,
        is_root: bool,
    ) -> Result<PackageExports, String> {
        let key = PackageKey::Dir(dir.to_path_buf());
        if let Some(exp) = self.visited.get(&key) {
            return Ok(exp.clone());
        }
        if !self.loading.insert(key.clone()) {
            return Ok(PackageExports::default());
        }

        // Check if this directory has its own manifest (e.g. a dependency module root)
        let own_manifest = find_enclosing_manifest(dir)?;
        let active_manifest = own_manifest.as_ref().or(manifest);

        let mut files: Vec<PathBuf> = Vec::new();
        let entries = fs::read_dir(dir)
            .map_err(|e| format!("failed to list package `{}`: {}", dir.display(), e))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let p = entry.path();
            if is_package_source_file(&p) {
                let is_test_file = is_test_source_file(&p);
                if is_test_file && mode != LoadMode::Test {
                    continue;
                }
                files.push(p);
            }
        }
        // Sort production files before `*_test.taut` files for deterministic order!
        files.sort_by(|a, b| {
            let at = is_test_source_file(a);
            let bt = is_test_source_file(b);
            at.cmp(&bt).then_with(|| a.cmp(b))
        });

        if files.is_empty() {
            self.loading.remove(&key);
            return Err(format!("no `.taut` files found in package `{}`", dir.display()));
        }

        let pkg_id = self.alloc_package_id();
        let stem = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let exp = self.load_package_files(dir, &files, pkg_id, &stem, mode, active_manifest, is_root)?;
        self.loading.remove(&key);
        self.visited.insert(key, exp.clone());
        Ok(exp)
    }

    fn load_single_file(
        &mut self,
        file: &Path,
        mode: LoadMode,
        manifest: Option<&TautManifest>,
        is_root: bool,
    ) -> Result<PackageExports, String> {
        let key = PackageKey::File(file.to_path_buf());
        if let Some(exp) = self.visited.get(&key) {
            return Ok(exp.clone());
        }
        if !self.loading.insert(key.clone()) {
            return Ok(PackageExports::default());
        }
        let own_manifest = find_enclosing_manifest(file)?;
        let active_manifest = own_manifest.as_ref().or(manifest);
        let parent = file.parent().unwrap_or_else(|| Path::new("."));
        let pkg_id = self.alloc_package_id();
        let stem = source_file_stem(file);
        let exp = self.load_package_files(
            parent,
            &[file.to_path_buf()],
            pkg_id,
            &stem,
            mode,
            active_manifest,
            is_root,
        )?;
        self.loading.remove(&key);
        self.visited.insert(key, exp.clone());
        Ok(exp)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_package_files(
        &mut self,
        pkg_dir: &Path,
        files: &[PathBuf],
        pkg_id: u32,
        stem: &str,
        mode: LoadMode,
        manifest: Option<&TautManifest>,
        is_root: bool,
    ) -> Result<PackageExports, String> {
        // Phase 1: parse all files in this package and collect imports + local items per file.
        struct ParsedFile {
            file_id: u32,
            path: PathBuf,
            is_test: bool,
            imports: Vec<(String, Option<String>, ImportKind, crate::span::Span, bool)>,
            items: Vec<Item>,
        }
        let mut parsed_files = Vec::new();
        let mut preloaded_exports: Vec<PackageExports> = Vec::new();
        for fpath in files {
            let canon = fs::canonicalize(fpath).unwrap_or_else(|_| fpath.to_path_buf());
            if !self.loaded_files.insert(canon.clone()) {
                if let Some(prev) = self.visited.get(&PackageKey::File(canon.clone())) {
                    preloaded_exports.push(prev.clone());
                } else if let Some(prev) = self.file_exports.get(&canon) {
                    preloaded_exports.push(prev.clone());
                } else if let Some(parent) = canon.parent() {
                    if let Some(prev) = self.visited.get(&PackageKey::Dir(parent.to_path_buf())) {
                        preloaded_exports.push(prev.clone());
                    }
                }
                continue;
            }
            let file_id = self.source_files.len() as u32;
            self.source_files.push(canon.to_string_lossy().into_owned());
            self.file_packages.push(pkg_id);
            self.file_visibility.push(FileVisibility {
                own_pkg_id: pkg_id,
                ..Default::default()
            });
            let is_test = is_test_source_file(&canon);
            if is_test {
                self.test_file_ids.push(file_id);
            }
            let raw_src = if let Some(ov) = self.file_overlays.get(&canon) {
                ov.clone()
            } else {
                fs::read_to_string(&canon)
                    .map_err(|e| format!("failed to read `{}`: {}", canon.display(), e))?
            };
            let src = if crate::literate::is_markdown_path(&canon) {
                crate::literate::extract_literate_taut(&raw_src)
            } else {
                raw_src
            };
            let prog = parse_with_file_id_cached(&src, file_id)
                .map_err(|e| format!("{}: {}", canon.display(), e))?;

            let mut imports = Vec::new();
            let mut local_items = Vec::new();
            for item in prog.items {
                match item {
                    Item::Import {
                        is_pub,
                        path,
                        alias,
                        kind,
                        span,
                    } => {
                        let k = kind.unwrap_or_else(|| ImportKind::FilePath(path.clone()));
                        imports.push((path, alias, k, span, is_pub));
                    }
                    Item::Fn(ref f) if f.is_test && mode != LoadMode::Test => {
                        // Production build strips inline `test fn` declarations!
                    }
                    other => local_items.push(other),
                }
            }
            parsed_files.push(ParsedFile {
                file_id,
                path: canon,
                is_test,
                imports,
                items: local_items,
            });
        }

        // Phase 1b: pre-index sibling files within this directory package so `import sibling`
        // resolves directly to the sibling's exports without re-entering `load_single_file`.
        let mut sibling_file_exports: BTreeMap<PathBuf, PackageExports> = BTreeMap::new();
        if parsed_files.len() > 1 {
            for pf in &parsed_files {
                let mut sexp = PackageExports::default();
                sexp.stem = source_file_stem(&pf.path);
                sexp.included_pkgs.insert(pkg_id);
                for item in &pf.items {
                    let (name, is_pub) = match item {
                        Item::Fn(f) => (Some(f.name.as_str()), f.is_pub && !pf.is_test),
                        Item::Const(c) => (Some(c.name.as_str()), c.is_pub && !pf.is_test),
                        Item::ExternFn(ef) => (Some(ef.name.as_str()), ef.is_pub && !pf.is_test),
                        Item::Record(r) => (Some(r.name.as_str()), r.is_pub && !pf.is_test),
                        Item::Enum(e) => (Some(e.name.as_str()), e.is_pub && !pf.is_test),
                        Item::Bitfield(b) => (Some(b.name.as_str()), b.is_pub && !pf.is_test),
                        Item::Union(u) => (Some(u.name.as_str()), u.is_pub && !pf.is_test),
                        Item::TypeAlias(t) => (Some(t.name.as_str()), t.is_pub && !pf.is_test),
                        Item::Interface(i) => (Some(i.name.as_str()), i.is_pub && !pf.is_test),
                        Item::Macro(m) => (Some(m.name.as_str()), m.is_pub && !pf.is_test),
                        Item::AttrDecl(a) => {
                            let canon = canonical_attr_id(a, &pf.path, manifest);
                            sexp.all_attrs.insert(a.name.clone());
                            if a.is_pub && !pf.is_test {
                                sexp.pub_attrs.insert(a.name.clone(), canon.clone());
                                sexp.pub_symbols.insert(a.name.clone(), canon);
                                sexp.pub_symbol_pkgs.entry(a.name.clone()).or_default().insert(pkg_id);
                            }
                            (Some(a.name.as_str()), false)
                        }
                        _ => (None, false),
                    };
                    if let Some(nm) = name {
                        sexp.all_symbols.insert(nm.to_string());
                        if is_pub {
                            sexp.pub_symbols.insert(nm.to_string(), nm.to_string());
                            sexp.pub_symbol_pkgs.entry(nm.to_string()).or_default().insert(pkg_id);
                        }
                    }
                }
                self.file_exports.insert(pf.path.clone(), sexp.clone());
                sibling_file_exports.insert(pf.path.clone(), sexp);
            }
            // Phase 1b: resolve every non-test file's `pub import` re-exports into both
            // `self.file_exports` and `sibling_file_exports` BEFORE Phase 2 resolves regular
            // imports, so any sibling or transitive dependency importing `pkg.facade_file` sees
            // all re-exported symbols and `pub attr`s regardless of file alphabetical order.
            for pf in &parsed_files {
                if pf.is_test || !pf.imports.iter().any(|(_, _, _, _, is_pub)| *is_pub) {
                    continue;
                }
                let mut f_pkgs = BTreeSet::new();
                let mut f_syms: BTreeMap<String, (String, BTreeSet<u32>)> = BTreeMap::new();
                let mut f_attrs: BTreeMap<String, String> = BTreeMap::new();
                for (raw_path, alias, kind, _span, is_pub_imp) in &pf.imports {
                    if !*is_pub_imp {
                        continue;
                    }
                    match kind {
                        ImportKind::Package(segments) => {
                            if let Ok(resolved) = resolve_dotted_import(
                                &pf.path,
                                pkg_dir,
                                segments,
                                manifest,
                                &self.root_patches,
                                &self.workspace_members_map,
                                true,
                            ) {
                                match resolved {
                                    ResolvedImportTarget::Dir(d) => {
                                        if let Ok(dep_exp) = self.load_dir_package(&d, LoadMode::Production, manifest, false) {
                                            f_pkgs.extend(&dep_exp.included_pkgs);
                                            for (orig, actual) in &dep_exp.pub_symbols {
                                                let entry = f_syms.entry(orig.clone()).or_insert_with(|| (actual.clone(), BTreeSet::new()));
                                                entry.1.extend(dep_exp.pkgs_for_symbol(orig));
                                            }
                                            for (orig, canon) in &dep_exp.pub_attrs {
                                                f_attrs.insert(orig.clone(), canon.clone());
                                            }
                                        }
                                    }
                                    ResolvedImportTarget::File(f) => {
                                        let dep_opt = if let Some(sib) = sibling_file_exports.get(&f) {
                                            Some(sib.clone())
                                        } else {
                                            self.load_single_file(&f, LoadMode::Production, manifest, false).ok()
                                        };
                                        if let Some(dep_exp) = dep_opt {
                                            f_pkgs.extend(&dep_exp.included_pkgs);
                                            for (orig, actual) in &dep_exp.pub_symbols {
                                                let entry = f_syms.entry(orig.clone()).or_insert_with(|| (actual.clone(), BTreeSet::new()));
                                                entry.1.extend(dep_exp.pkgs_for_symbol(orig));
                                            }
                                            for (orig, canon) in &dep_exp.pub_attrs {
                                                f_attrs.insert(orig.clone(), canon.clone());
                                            }
                                        }
                                    }
                                    ResolvedImportTarget::ItemInDir { dir: d, item } => {
                                        if let Ok(dep_exp) = self.load_dir_package(&d, LoadMode::Production, manifest, false) {
                                            if let Ok(target_sym) = resolve_imported_item(&dep_exp, &item, raw_path) {
                                                let pkgs = dep_exp.pkgs_for_symbol(&item);
                                                let local_name = alias.clone().unwrap_or_else(|| item.clone());
                                                f_pkgs.extend(&pkgs);
                                                let entry = f_syms.entry(local_name.clone()).or_insert_with(|| (target_sym, BTreeSet::new()));
                                                entry.1.extend(&pkgs);
                                                if let Some(canon) = dep_exp.pub_attrs.get(&item) {
                                                    f_attrs.insert(local_name, canon.clone());
                                                }
                                            }
                                        }
                                    }
                                    ResolvedImportTarget::ItemInFile { file: f, item } => {
                                        let dep_opt = if let Some(sib) = sibling_file_exports.get(&f) {
                                            Some(sib.clone())
                                        } else {
                                            self.load_single_file(&f, LoadMode::Production, manifest, false).ok()
                                        };
                                        if let Some(dep_exp) = dep_opt {
                                            if let Ok(target_sym) = resolve_imported_item(&dep_exp, &item, raw_path) {
                                                let pkgs = dep_exp.pkgs_for_symbol(&item);
                                                let local_name = alias.clone().unwrap_or_else(|| item.clone());
                                                f_pkgs.extend(&pkgs);
                                                let entry = f_syms.entry(local_name.clone()).or_insert_with(|| (target_sym, BTreeSet::new()));
                                                entry.1.extend(&pkgs);
                                                if let Some(canon) = dep_exp.pub_attrs.get(&item) {
                                                    f_attrs.insert(local_name, canon.clone());
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ImportKind::Glob(segments) => {
                            if let Ok(resolved) = resolve_dotted_import(
                                &pf.path,
                                pkg_dir,
                                segments,
                                manifest,
                                &self.root_patches,
                                &self.workspace_members_map,
                                false,
                            ) {
                                let dep_opt = match resolved {
                                    ResolvedImportTarget::Dir(d) => self.load_dir_package(&d, LoadMode::Production, manifest, false).ok(),
                                    ResolvedImportTarget::File(f) => sibling_file_exports.get(&f).cloned().or_else(|| self.load_single_file(&f, LoadMode::Production, manifest, false).ok()),
                                    _ => None,
                                };
                                if let Some(dep_exp) = dep_opt {
                                    f_pkgs.extend(&dep_exp.included_pkgs);
                                    for (orig, actual) in &dep_exp.pub_symbols {
                                        let entry = f_syms.entry(orig.clone()).or_insert_with(|| (actual.clone(), BTreeSet::new()));
                                        entry.1.extend(dep_exp.pkgs_for_symbol(orig));
                                    }
                                    for (orig, canon) in &dep_exp.pub_attrs {
                                        f_attrs.insert(orig.clone(), canon.clone());
                                    }
                                }
                            }
                        }
                        ImportKind::Selective { segments, names } => {
                            if let Ok(resolved) = resolve_dotted_import(
                                &pf.path,
                                pkg_dir,
                                segments,
                                manifest,
                                &self.root_patches,
                                &self.workspace_members_map,
                                false,
                            ) {
                                let dep_opt = match resolved {
                                    ResolvedImportTarget::Dir(d) => self.load_dir_package(&d, LoadMode::Production, manifest, false).ok(),
                                    ResolvedImportTarget::File(f) => sibling_file_exports.get(&f).cloned().or_else(|| self.load_single_file(&f, LoadMode::Production, manifest, false).ok()),
                                    _ => None,
                                };
                                if let Some(dep_exp) = dep_opt {
                                    for named in names {
                                        if let Ok(target_sym) = resolve_imported_item(&dep_exp, &named.name, raw_path) {
                                            let pkgs = dep_exp.pkgs_for_symbol(&named.name);
                                            let local_name = named.alias.clone().unwrap_or_else(|| named.name.clone());
                                            f_pkgs.extend(&pkgs);
                                            let entry = f_syms.entry(local_name.clone()).or_insert_with(|| (target_sym, BTreeSet::new()));
                                            entry.1.extend(&pkgs);
                                            if let Some(canon) = dep_exp.pub_attrs.get(&named.name) {
                                                f_attrs.insert(local_name, canon.clone());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ImportKind::FilePath(_) => {}
                    }
                }
                for map in [&mut self.file_exports, &mut sibling_file_exports] {
                    if let Some(sexp) = map.get_mut(&pf.path) {
                        sexp.included_pkgs.extend(&f_pkgs);
                        for (sym, (actual, pkgs)) in &f_syms {
                            sexp.all_symbols.insert(sym.clone());
                            sexp.pub_symbols.entry(sym.clone()).or_insert_with(|| actual.clone());
                            sexp.pub_symbol_pkgs.entry(sym.clone()).or_default().extend(pkgs);
                        }
                        for (attr_name, canon) in &f_attrs {
                            sexp.all_attrs.insert(attr_name.clone());
                            sexp.pub_attrs.entry(attr_name.clone()).or_insert_with(|| canon.clone());
                        }
                    }
                }
            }
        }

        // Phase 2: resolve & load all imported dependency packages (ALWAYS in Production mode!)
        let mut file_bindings: Vec<LocalBindings> = Vec::with_capacity(parsed_files.len());
        let mut reexport_symbols: BTreeMap<String, (String, BTreeSet<u32>)> = BTreeMap::new();
        let mut reexport_attrs: BTreeMap<String, String> = BTreeMap::new();
        let mut reexport_pkgs: BTreeSet<u32> = BTreeSet::new();
        for pf in &parsed_files {
            let mut bindings = LocalBindings::default();
            let mut glob_pkgs: Vec<u32> = Vec::new();
            let mut direct_items: BTreeMap<String, Vec<u32>> = BTreeMap::new();
            let mut imported_namespaces: BTreeMap<String, (Vec<u32>, String)> = BTreeMap::new();

            for (raw_path, alias, kind, _span, is_pub_imp) in &pf.imports {
                let do_reexport = *is_pub_imp && !pf.is_test;
                match kind {
                    ImportKind::FilePath(rel) => {
                        let suggested = rel
                            .trim_start_matches("./")
                            .trim_start_matches("../")
                            .trim_end_matches(".taut")
                            .replace('/', ".");
                        return Err(format!(
                            "error[E0109]: string-path import `import \"{}\"` in `{}` is removed; use dotted module import `import {}` (access via `mod.sym`), `import {}.*`, or `import {}.{{Name}}`",
                            rel,
                            pf.path.display(),
                            suggested,
                            suggested,
                            suggested
                        ));
                    }
                    ImportKind::Package(segments) => {
                        let resolved = resolve_dotted_import(
                            &pf.path,
                            pkg_dir,
                            segments,
                            manifest,
                            &self.root_patches,
                            &self.workspace_members_map,
                            true,
                        )?;
                        match resolved {
                            ResolvedImportTarget::Dir(d) => {
                                let dep_exp = self.load_dir_package(
                                    &d,
                                    LoadMode::Production,
                                    manifest,
                                    false,
                                )?;
                                if do_reexport {
                                    reexport_pkgs.extend(&dep_exp.included_pkgs);
                                    for (orig, actual) in &dep_exp.pub_symbols {
                                        let entry = reexport_symbols
                                            .entry(orig.clone())
                                            .or_insert_with(|| (actual.clone(), BTreeSet::new()));
                                        entry.1.extend(dep_exp.pkgs_for_symbol(orig));
                                    }
                                    for (orig, canon) in &dep_exp.pub_attrs {
                                        reexport_attrs.insert(orig.clone(), canon.clone());
                                    }
                                }
                                let imp_path = segments.join(".");
                                let ns = alias
                                    .clone()
                                    .unwrap_or_else(|| segments.last().cloned().unwrap_or_default());
                                imported_namespaces.insert(
                                    ns.clone(),
                                    (dep_exp.included_pkgs_vec(), imp_path.clone()),
                                );
                                bindings.namespaces.insert(ns, dep_exp.clone());
                                if alias.is_none() && segments.len() > 1 {
                                    bindings.namespaces.insert(imp_path, dep_exp);
                                }
                            }
                            ResolvedImportTarget::File(f) => {
                                let dep_exp = if let Some(sib) = sibling_file_exports.get(&f) {
                                    sib.clone()
                                } else {
                                    self.load_single_file(
                                        &f,
                                        LoadMode::Production,
                                        manifest,
                                        false,
                                    )?
                                };
                                if do_reexport {
                                    reexport_pkgs.extend(&dep_exp.included_pkgs);
                                    for (orig, actual) in &dep_exp.pub_symbols {
                                        let entry = reexport_symbols
                                            .entry(orig.clone())
                                            .or_insert_with(|| (actual.clone(), BTreeSet::new()));
                                        entry.1.extend(dep_exp.pkgs_for_symbol(orig));
                                    }
                                    for (orig, canon) in &dep_exp.pub_attrs {
                                        reexport_attrs.insert(orig.clone(), canon.clone());
                                    }
                                }
                                let imp_path = segments.join(".");
                                let ns = alias
                                    .clone()
                                    .unwrap_or_else(|| segments.last().cloned().unwrap_or_default());
                                imported_namespaces.insert(
                                    ns.clone(),
                                    (dep_exp.included_pkgs_vec(), imp_path.clone()),
                                );
                                bindings.namespaces.insert(ns, dep_exp.clone());
                                if alias.is_none() && segments.len() > 1 {
                                    bindings.namespaces.insert(imp_path, dep_exp);
                                }
                            }
                            ResolvedImportTarget::ItemInDir { dir: d, item } => {
                                let dep_exp = self.load_dir_package(
                                    &d,
                                    LoadMode::Production,
                                    manifest,
                                    false,
                                )?;
                                let target_sym = resolve_imported_item(&dep_exp, &item, raw_path)?;
                                let pkgs = dep_exp.pkgs_for_symbol(&item);
                                let local_name = alias.clone().unwrap_or_else(|| item.clone());
                                if do_reexport {
                                    reexport_pkgs.extend(&pkgs);
                                    let entry = reexport_symbols
                                        .entry(local_name.clone())
                                        .or_insert_with(|| (target_sym.clone(), BTreeSet::new()));
                                    entry.1.extend(&pkgs);
                                    if let Some(canon_attr) = dep_exp.pub_attrs.get(&item) {
                                        reexport_attrs.insert(local_name.clone(), canon_attr.clone());
                                    }
                                }
                                if let Some(canon_attr) = dep_exp.pub_attrs.get(&item) {
                                    bindings
                                        .direct_attrs
                                        .insert(local_name.clone(), canon_attr.clone());
                                }
                                if local_name != target_sym {
                                    bindings
                                        .direct_aliases
                                        .insert(local_name, (target_sym, pkgs));
                                } else {
                                    extend_direct_items(&mut direct_items, &target_sym, &pkgs);
                                }
                            }
                            ResolvedImportTarget::ItemInFile { file: f, item } => {
                                let dep_exp = if let Some(sib) = sibling_file_exports.get(&f) {
                                    sib.clone()
                                } else {
                                    self.load_single_file(
                                        &f,
                                        LoadMode::Production,
                                        manifest,
                                        false,
                                    )?
                                };
                                let target_sym = resolve_imported_item(&dep_exp, &item, raw_path)?;
                                let pkgs = dep_exp.pkgs_for_symbol(&item);
                                let local_name = alias.clone().unwrap_or_else(|| item.clone());
                                if do_reexport {
                                    reexport_pkgs.extend(&pkgs);
                                    let entry = reexport_symbols
                                        .entry(local_name.clone())
                                        .or_insert_with(|| (target_sym.clone(), BTreeSet::new()));
                                    entry.1.extend(&pkgs);
                                    if let Some(canon_attr) = dep_exp.pub_attrs.get(&item) {
                                        reexport_attrs.insert(local_name.clone(), canon_attr.clone());
                                    }
                                }
                                if let Some(canon_attr) = dep_exp.pub_attrs.get(&item) {
                                    bindings
                                        .direct_attrs
                                        .insert(local_name.clone(), canon_attr.clone());
                                }
                                if local_name != target_sym {
                                    bindings
                                        .direct_aliases
                                        .insert(local_name, (target_sym, pkgs));
                                } else {
                                    extend_direct_items(&mut direct_items, &target_sym, &pkgs);
                                }
                            }
                        }
                    }
                    ImportKind::Glob(segments) => {
                        let resolved = resolve_dotted_import(
                            &pf.path,
                            pkg_dir,
                            segments,
                            manifest,
                            &self.root_patches,
                            &self.workspace_members_map,
                            false,
                        )?;
                        let dep_exp = match resolved {
                            ResolvedImportTarget::Dir(d) => self.load_dir_package(
                                &d,
                                LoadMode::Production,
                                manifest,
                                false,
                            )?,
                            ResolvedImportTarget::File(f) => {
                                if let Some(sib) = sibling_file_exports.get(&f) {
                                    sib.clone()
                                } else {
                                    self.load_single_file(
                                        &f,
                                        LoadMode::Production,
                                        manifest,
                                        false,
                                    )?
                                }
                            }
                            _ => {
                                return Err(format!(
                                    "wildcard import `{}.*` must target a package",
                                    segments.join(".")
                                ));
                            }
                        };
                        if do_reexport {
                            reexport_pkgs.extend(&dep_exp.included_pkgs);
                            for (orig, actual) in &dep_exp.pub_symbols {
                                let entry = reexport_symbols
                                    .entry(orig.clone())
                                    .or_insert_with(|| (actual.clone(), BTreeSet::new()));
                                entry.1.extend(dep_exp.pkgs_for_symbol(orig));
                            }
                            for (orig, canon) in &dep_exp.pub_attrs {
                                reexport_attrs.insert(orig.clone(), canon.clone());
                            }
                        }
                        for pid in dep_exp.included_pkgs_vec() {
                            if !glob_pkgs.contains(&pid) {
                                glob_pkgs.push(pid);
                            }
                        }
                        for (orig, actual) in &dep_exp.pub_symbols {
                            if orig != actual {
                                bindings.direct_aliases.insert(
                                    orig.clone(),
                                    (actual.clone(), dep_exp.pkgs_for_symbol(orig)),
                                );
                            }
                        }
                        for (orig, canon) in &dep_exp.pub_attrs {
                            bindings.direct_attrs.insert(orig.clone(), canon.clone());
                        }
                    }
                    ImportKind::Selective { segments, names } => {
                        let resolved = resolve_dotted_import(
                            &pf.path,
                            pkg_dir,
                            segments,
                            manifest,
                            &self.root_patches,
                            &self.workspace_members_map,
                            false,
                        )?;
                        let dep_exp = match resolved {
                            ResolvedImportTarget::Dir(d) => self.load_dir_package(
                                &d,
                                LoadMode::Production,
                                manifest,
                                false,
                            )?,
                            ResolvedImportTarget::File(f) => {
                                if let Some(sib) = sibling_file_exports.get(&f) {
                                    sib.clone()
                                } else {
                                    self.load_single_file(
                                        &f,
                                        LoadMode::Production,
                                        manifest,
                                        false,
                                    )?
                                }
                            }
                            _ => {
                                return Err(format!(
                                    "selective import `{}.{{...}}` must target a package",
                                    segments.join(".")
                                ));
                            }
                        };
                        for named in names {
                            let target_sym =
                                resolve_imported_item(&dep_exp, &named.name, raw_path)?;
                            let pkgs = dep_exp.pkgs_for_symbol(&named.name);
                            let local_name = named
                                .alias
                                .clone()
                                .unwrap_or_else(|| named.name.clone());
                            if do_reexport {
                                reexport_pkgs.extend(&pkgs);
                                let entry = reexport_symbols
                                    .entry(local_name.clone())
                                    .or_insert_with(|| (target_sym.clone(), BTreeSet::new()));
                                entry.1.extend(&pkgs);
                                if let Some(canon_attr) = dep_exp.pub_attrs.get(&named.name) {
                                    reexport_attrs.insert(local_name.clone(), canon_attr.clone());
                                }
                            }
                            if let Some(canon_attr) = dep_exp.pub_attrs.get(&named.name) {
                                bindings
                                    .direct_attrs
                                    .insert(local_name.clone(), canon_attr.clone());
                            }
                            if local_name != target_sym {
                                bindings
                                    .direct_aliases
                                    .insert(local_name, (target_sym, pkgs));
                            } else {
                                extend_direct_items(&mut direct_items, &target_sym, &pkgs);
                            }
                        }
                    }
                }
            }
            if let Some(vis) = self.file_visibility.get_mut(pf.file_id as usize) {
                vis.glob_pkgs = glob_pkgs;
                vis.direct_items = direct_items;
                vis.imported_namespaces = imported_namespaces;
            }
            file_bindings.push(bindings);
        }

        // Phase 3: check for function/const/type-alias name collisions against already-loaded packages.
        // - Intra-package overloads (same `fn` name, distinct signatures in this package) NEVER collide.
        // - Complementary cross-package overloads (e.g. `abs(Int)` in `std/core/types` + `abs(Float)`
        //   in `std/math/math`) have disjoint erased signatures and merge cleanly under one name.
        // - Only a non-root dependency defining the SAME `(fn_name, erased_param_sig)` (or colliding
        //   with a `const`) gets alpha-renamed inside its package to `__p{pkg_id}__{name}`.
        let mut pkg_renames: BTreeMap<String, String> = BTreeMap::new();
        let mut exports = PackageExports {
            package_id: pkg_id,
            included_pkgs: BTreeSet::from([pkg_id]),
            stem: stem.to_string(),
            pub_symbols: BTreeMap::new(),
            pub_symbol_pkgs: BTreeMap::new(),
            all_symbols: BTreeSet::new(),
            pub_attrs: BTreeMap::new(),
            all_attrs: BTreeSet::new(),
        };
        for prev in preloaded_exports {
            exports.included_pkgs.extend(prev.included_pkgs);
            for (k, v) in prev.pub_symbols {
                exports.pub_symbols.entry(k).or_insert(v);
            }
            for (k, ps) in prev.pub_symbol_pkgs {
                exports.pub_symbol_pkgs.entry(k).or_default().extend(ps);
            }
            for s in prev.all_symbols {
                exports.all_symbols.insert(s);
            }
            for (k, v) in prev.pub_attrs {
                exports.pub_attrs.entry(k).or_insert(v);
            }
            for a in prev.all_attrs {
                exports.all_attrs.insert(a);
            }
        }
        let mut pkg_local_attrs: BTreeMap<String, String> = BTreeMap::new();

        // Snapshot type aliases visible to this package so `overload_sig_key` expands local aliases.
        let mut pkg_type_aliases = self.global_type_aliases.clone();
        for pf in &parsed_files {
            for item in &pf.items {
                if let Item::TypeAlias(t) = item {
                    pkg_type_aliases.insert(t.name.clone(), t.clone());
                }
            }
        }

        // Pre-detect which function names in this package collide with an ALREADY-loaded package's
        // identical `(name, sig_key)` or const name (never colliding with sibling overloads in this pkg).
        let mut colliding_fn_names: BTreeSet<String> = BTreeSet::new();
        for pf in &parsed_files {
            for item in &pf.items {
                if let Item::Fn(f) = item {
                    if (!is_root || !f.is_pub) && f.name != "main" && !f.is_test {
                        let sig = overload_sig_key(&f.params, &f.type_params, &pkg_type_aliases);
                        let collides_const = self.global_const_names.contains(&f.name);
                        let collides_fn = self
                            .global_fn_sigs
                            .get(&f.name)
                            .is_some_and(|sigs| sigs.contains(&sig));
                        if collides_const || collides_fn {
                            colliding_fn_names.insert(f.name.clone());
                        }
                    }
                }
            }
        }

        let mut newly_claimed_fns: Vec<(String, String)> = Vec::new();
        let mut newly_claimed_consts: Vec<String> = Vec::new();
        let mut newly_claimed_type_aliases: Vec<(String, TypeAliasDecl)> = Vec::new();

        for pf in &parsed_files {
            for item in &pf.items {
                match item {
                    Item::Fn(f) => {
                        exports.all_symbols.insert(f.name.clone());
                        let actual = if colliding_fn_names.contains(&f.name) {
                            let mangled = format!("__p{}__{}", pkg_id, f.name);
                            pkg_renames.insert(f.name.clone(), mangled.clone());
                            mangled
                        } else {
                            f.name.clone()
                        };
                        let sig = overload_sig_key(&f.params, &f.type_params, &pkg_type_aliases);
                        newly_claimed_fns.push((actual.clone(), sig));
                        if f.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(f.name.clone(), actual);
                            exports.pub_symbol_pkgs.entry(f.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::Const(c) => {
                        exports.all_symbols.insert(c.name.clone());
                        let collides = self.global_const_names.contains(&c.name)
                            || self.global_fn_sigs.contains_key(&c.name);
                        let actual = if !is_root && collides {
                            let mangled = format!("__p{}__{}", pkg_id, c.name);
                            pkg_renames.insert(c.name.clone(), mangled.clone());
                            mangled
                        } else {
                            c.name.clone()
                        };
                        newly_claimed_consts.push(actual.clone());
                        if c.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(c.name.clone(), actual);
                            exports.pub_symbol_pkgs.entry(c.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::ExternFn(ef) => {
                        exports.all_symbols.insert(ef.name.clone());
                        if ef.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(ef.name.clone(), ef.name.clone());
                            exports.pub_symbol_pkgs.entry(ef.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::Record(r) => {
                        exports.all_symbols.insert(r.name.clone());
                        if r.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(r.name.clone(), r.name.clone());
                            exports.pub_symbol_pkgs.entry(r.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::Enum(e) => {
                        exports.all_symbols.insert(e.name.clone());
                        if e.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(e.name.clone(), e.name.clone());
                            exports.pub_symbol_pkgs.entry(e.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::Bitfield(b) => {
                        exports.all_symbols.insert(b.name.clone());
                        if b.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(b.name.clone(), b.name.clone());
                            exports.pub_symbol_pkgs.entry(b.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::Union(u) => {
                        exports.all_symbols.insert(u.name.clone());
                        if u.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(u.name.clone(), u.name.clone());
                            exports.pub_symbol_pkgs.entry(u.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::TypeAlias(t) => {
                        exports.all_symbols.insert(t.name.clone());
                        let actual = if self.global_type_alias_names.contains(&t.name) {
                            let mangled = format!("__p{}__{}", pkg_id, t.name);
                            pkg_renames.insert(t.name.clone(), mangled.clone());
                            mangled
                        } else {
                            t.name.clone()
                        };
                        let mut ta_reg = t.clone();
                        ta_reg.name = actual.clone();
                        newly_claimed_type_aliases.push((actual.clone(), ta_reg));
                        if t.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(t.name.clone(), actual);
                            exports.pub_symbol_pkgs.entry(t.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::Interface(i) => {
                        exports.all_symbols.insert(i.name.clone());
                        if i.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(i.name.clone(), i.name.clone());
                            exports.pub_symbol_pkgs.entry(i.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::Macro(m) => {
                        exports.all_symbols.insert(m.name.clone());
                        if m.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(m.name.clone(), m.name.clone());
                            exports.pub_symbol_pkgs.entry(m.name.clone()).or_default().insert(pkg_id);
                        }
                    }
                    Item::AttrDecl(a) => {
                        let orig = a.name.clone();
                        let canon = canonical_attr_id(a, &pf.path, manifest);
                        pkg_local_attrs.insert(orig.clone(), canon.clone());
                        exports.all_symbols.insert(orig.clone());
                        exports.all_attrs.insert(orig.clone());
                        if a.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(orig.clone(), canon.clone());
                            exports.pub_attrs.insert(orig.clone(), canon.clone());
                            exports.pub_symbol_pkgs.entry(orig).or_default().insert(pkg_id);
                        }
                    }
                    _ => {}
                }
            }
        }

        for (fname, sig) in newly_claimed_fns {
            self.global_fn_sigs.entry(fname).or_default().insert(sig);
        }
        for cname in newly_claimed_consts {
            self.global_const_names.insert(cname);
        }
        for (tname, ta) in newly_claimed_type_aliases {
            self.global_type_alias_names.insert(tname.clone());
            self.global_type_aliases.insert(tname, ta);
        }

        // Merge `pub import` re-exports into this package's public exports (local items win on conflict).
        exports.included_pkgs.extend(reexport_pkgs);
        for (sym, (actual, pkgs)) in reexport_symbols {
            exports.all_symbols.insert(sym.clone());
            exports.pub_symbols.entry(sym.clone()).or_insert(actual);
            exports
                .pub_symbol_pkgs
                .entry(sym)
                .or_default()
                .extend(pkgs);
        }
        for (attr_name, canon) in reexport_attrs {
            exports.all_attrs.insert(attr_name.clone());
            exports.pub_attrs.entry(attr_name).or_insert(canon);
        }

        // Phase 4: rewrite namespace qualifiers & local/collision aliases inside each file's items,
        // recording every qualified access span into `self.file_visibility[pf.file_id]`.
        for (mut pf, mut bindings) in parsed_files.into_iter().zip(file_bindings.into_iter()) {
            for (orig, mangled) in &pkg_renames {
                for ns_exp in bindings.namespaces.values_mut() {
                    if ns_exp.included_pkgs.contains(&pkg_id) {
                        if let Some(actual) = ns_exp.pub_symbols.get_mut(orig) {
                            if actual == orig {
                                *actual = mangled.clone();
                            }
                        }
                    }
                }
                for (mapped, pkgs) in bindings.direct_aliases.values_mut() {
                    if pkgs.contains(&pkg_id) && mapped == orig {
                        *mapped = mangled.clone();
                    }
                }
                bindings
                    .direct_aliases
                    .entry(orig.clone())
                    .or_insert_with(|| (mangled.clone(), Vec::new()));
            }
            for (orig, canon) in &pkg_local_attrs {
                bindings
                    .direct_attrs
                    .entry(orig.clone())
                    .or_insert_with(|| canon.clone());
            }
            let vis = &mut self.file_visibility[pf.file_id as usize];
            for item in &mut pf.items {
                if let Item::AttrDecl(a) = item {
                    let canon = canonical_attr_id(a, &pf.path, manifest);
                    a.canonical_name = Some(canon.clone());
                    a.name = canon;
                } else if let Item::Fn(f) = item {
                    if let Some(mangled) = pkg_renames.get(&f.name) {
                        f.name = mangled.clone();
                    }
                } else if let Item::Const(c) = item {
                    if let Some(mangled) = pkg_renames.get(&c.name) {
                        c.name = mangled.clone();
                    }
                } else if let Item::TypeAlias(t) = item {
                    if let Some(mangled) = pkg_renames.get(&t.name) {
                        t.name = mangled.clone();
                    }
                }
                if !bindings.namespaces.is_empty()
                    || !bindings.direct_aliases.is_empty()
                    || !bindings.direct_attrs.is_empty()
                {
                    rewrite_item_bindings(item, &bindings, vis, &mut self.attr_diagnostics);
                }
            }
            self.out_items.extend(pf.items);
        }

        Ok(exports)
    }
}

fn extend_direct_items(
    direct_items: &mut BTreeMap<String, Vec<u32>>,
    sym: &str,
    pkgs: &[u32],
) {
    let entry = direct_items.entry(sym.to_string()).or_default();
    for &p in pkgs {
        if !entry.contains(&p) {
            entry.push(p);
        }
    }
}

fn resolve_imported_item(
    dep_exp: &PackageExports,
    item_name: &str,
    import_path: &str,
) -> Result<String, String> {
    if let Some(actual) = dep_exp.pub_symbols.get(item_name) {
        return Ok(actual.clone());
    }
    if dep_exp.all_symbols.contains(item_name) {
        return Err(format!(
            "error[E0105]: cannot import private item `{}` from `{}` (mark it `pub` to export)",
            item_name, import_path
        ));
    }
    Err(format!(
        "error[E0106]: item `{}` not found in package `{}`",
        item_name, import_path
    ))
}

fn is_valid_std_dir(p: &Path) -> bool {
    p.is_dir() && p.join("core").is_dir()
}

fn find_std_root(start: &Path) -> Option<PathBuf> {
    // 1. Explicit environment override (`TAUT_STD_DIR` or `TAUT_HOME/std`)
    if let Some(env_dir) = std::env::var_os("TAUT_STD_DIR") {
        let cand = PathBuf::from(env_dir);
        if is_valid_std_dir(&cand) {
            return Some(cand);
        }
    }
    if let Some(home_dir) = std::env::var_os("TAUT_HOME") {
        let cand = PathBuf::from(home_dir).join("std");
        if is_valid_std_dir(&cand) {
            return Some(cand);
        }
    }
    // 2. Local project / workspace ancestor walk & CWD
    let base = if start.is_file() {
        start.parent().unwrap_or_else(|| Path::new("."))
    } else {
        start
    };
    let mut cur = fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf());
    for _ in 0..12 {
        let cand = cur.join("std");
        if is_valid_std_dir(&cand) {
            return Some(cand);
        }
        if !cur.pop() {
            break;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join("std");
        if is_valid_std_dir(&cand) {
            return Some(cand);
        }
    }
    // 3. Installed release / package-manager layout relative to `taut` binary:
    //    <exe_dir>/std, <prefix>/std, <prefix>/share/taut/std (Homebrew, .deb, .rpm), <prefix>/lib/taut/std
    if let Ok(exe) = std::env::current_exe() {
        let resolved_exe = fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(exe_dir) = resolved_exe.parent() {
            let mut rel_candidates = vec![exe_dir.join("std")];
            if let Some(prefix) = exe_dir.parent() {
                rel_candidates.push(prefix.join("std"));
                rel_candidates.push(prefix.join("share").join("taut").join("std"));
                rel_candidates.push(prefix.join("lib").join("taut").join("std"));
            }
            for cand in rel_candidates {
                if is_valid_std_dir(&cand) {
                    return Some(cand);
                }
            }
        }
    }
    // 4. Compile-time fallback to workspace `std/` directory
    let repo_std = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|r| r.join("std"));
    if let Some(s) = repo_std {
        if s.is_dir() {
            return Some(s);
        }
    }
    None
}

fn resolve_under_base(
    base: &Path,
    tail: &[String],
    allow_item_leaf: bool,
) -> Option<ResolvedImportTarget> {
    let mut p = base.to_path_buf();
    for seg in tail {
        p.push(seg);
    }
    // 1. Exact `.taut` or literate `.taut.md` file match (e.g. `std/collections/map.taut` or `demo/math.taut.md`)
    let as_file = p.with_extension("taut");
    if as_file.is_file() {
        return Some(ResolvedImportTarget::File(
            fs::canonicalize(&as_file).unwrap_or(as_file),
        ));
    }
    let as_lit_md = PathBuf::from(format!("{}.taut.md", p.display()));
    if as_lit_md.is_file() {
        return Some(ResolvedImportTarget::File(
            fs::canonicalize(&as_lit_md).unwrap_or(as_lit_md),
        ));
    }
    // 2. Directory package match (containing at least one `.taut` or `.taut.md` file!)
    if p.is_dir() && dir_has_tn_files(&p) {
        return Some(ResolvedImportTarget::Dir(
            fs::canonicalize(&p).unwrap_or(p),
        ));
    }
    // 3. Item-leaf match (e.g. `import std.text.contains` or `import codec.parser.answer`)
    if allow_item_leaf && tail.len() >= 2 {
        let item = tail.last()?.clone();
        let parent_tail = &tail[..tail.len() - 1];
        let mut parent_p = base.to_path_buf();
        for seg in parent_tail {
            parent_p.push(seg);
        }
        let parent_file = parent_p.with_extension("taut");
        if parent_file.is_file() {
            return Some(ResolvedImportTarget::ItemInFile {
                file: fs::canonicalize(&parent_file).unwrap_or(parent_file),
                item,
            });
        }
        let parent_lit_md = PathBuf::from(format!("{}.taut.md", parent_p.display()));
        if parent_lit_md.is_file() {
            return Some(ResolvedImportTarget::ItemInFile {
                file: fs::canonicalize(&parent_lit_md).unwrap_or(parent_lit_md),
                item,
            });
        }
        if parent_p.is_dir() && dir_has_tn_files(&parent_p) {
            return Some(ResolvedImportTarget::ItemInDir {
                dir: fs::canonicalize(&parent_p).unwrap_or(parent_p),
                item,
            });
        }
    }
    None
}

fn dir_has_tn_files(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for e in rd.flatten() {
        let p = e.path();
        if is_package_source_file(&p) {
            return true;
        }
    }
    false
}

fn resolve_dotted_import(
    current_file: &Path,
    pkg_dir: &Path,
    segments: &[String],
    manifest: Option<&TautManifest>,
    root_patches: &BTreeMap<String, (PathBuf, DepSpec)>,
    workspace_members: &BTreeMap<String, PathBuf>,
    allow_item_leaf: bool,
) -> Result<ResolvedImportTarget, String> {
    if segments.is_empty() {
        return Err("empty import path".into());
    }
    let root_seg = &segments[0];
    let tail = &segments[1..];

    // 1. Standard library: `std.<rest>`
    if root_seg == "std" {
        if let Some(std_root) = find_std_root(current_file) {
            if let Some(res) = resolve_under_base(&std_root, tail, allow_item_leaf) {
                return Ok(res);
            }
        }
    }

    // 1b. Root/workspace `[patch.<dep>]` override takes top priority across entire transitive graph!
    if let Some((patch_root, patch_spec)) = root_patches.get(root_seg) {
        if let Some(dep_base) = resolve_dep_dir(patch_root, root_seg, patch_spec) {
            let dep_canon = fs::canonicalize(&dep_base).unwrap_or(dep_base);
            if let Some(res) = resolve_under_base(&dep_canon, tail, allow_item_leaf) {
                return Ok(res);
            }
        }
    }

    // 2. Current module root from `taut.toml`: `<module_name>.<rest>`
    if let Some(m) = manifest {
        if !m.name.is_empty() && root_seg == &m.name {
            if let Some(res) = resolve_under_base(&m.root_dir, tail, allow_item_leaf) {
                return Ok(res);
            }
        }
        // 3. Declared dependency in `taut.toml`: `<dep_name>.<rest>` (supports path, git, and registry deps!)
        if let Some(dep) = m.dependencies.get(root_seg) {
            if let Some(dep_base) = resolve_dep_dir(&m.root_dir, root_seg, dep) {
                let dep_canon = fs::canonicalize(&dep_base).unwrap_or(dep_base);
                if let Some(res) = resolve_under_base(&dep_canon, tail, allow_item_leaf) {
                    return Ok(res);
                }
            }
        }
    }

    // 3b. Workspace sibling package (declared in `[workspace] members = [...]`)
    if let Some(mem_dir) = workspace_members.get(root_seg) {
        let dep_canon = fs::canonicalize(mem_dir).unwrap_or_else(|_| mem_dir.clone());
        if let Some(res) = resolve_under_base(&dep_canon, tail, allow_item_leaf) {
            return Ok(res);
        }
    }

    // 4. Relative to current package directory (or parent workspace directory)
    if let Some(res) = resolve_under_base(pkg_dir, segments, allow_item_leaf) {
        return Ok(res);
    }
    if let Some(parent) = pkg_dir.parent() {
        if let Some(res) = resolve_under_base(parent, segments, allow_item_leaf) {
            return Ok(res);
        }
    }

    Err(format!(
        "cannot resolve package import `{}` from `{}`",
        segments.join("."),
        current_file.display()
    ))
}

// =========================================================================
// AST Namespace & Selective-Import Rewriter (with Strict Span Visibility)
// =========================================================================

fn record_qualified_span(vis: &mut FileVisibility, span: crate::span::Span, pkgs: Vec<u32>) {
    if !pkgs.is_empty() {
        vis.qualified_spans.insert((span.start, span.end), pkgs);
    }
}

fn resolve_qualified_symbol(
    full: &str,
    bindings: &LocalBindings,
) -> Option<(String, Vec<u32>)> {
    if let Some((direct, pkgs)) = bindings.direct_aliases.get(full) {
        return Some((direct.clone(), pkgs.clone()));
    }
    // Try longest matching namespace prefix (supports both `subpkg.Foo` and `pkg.subpkg.Foo`)
    if let Some(dot) = full.rfind('.') {
        let prefix = &full[..dot];
        let leaf = &full[dot + 1..];
        if let Some(exp) = bindings.namespaces.get(prefix) {
            if let Some(actual) = exp.pub_symbols.get(leaf) {
                return Some((actual.clone(), exp.pkgs_for_symbol(leaf)));
            }
            let prefixed = format!("{}_{}", exp.stem, leaf);
            if let Some(actual) = exp.pub_symbols.get(&prefixed) {
                return Some((actual.clone(), exp.pkgs_for_symbol(&prefixed)));
            }
            if exp.all_symbols.contains(leaf) {
                // Keep leaf so verifier emits E0105 on cross-package private access!
                return Some((leaf.to_string(), exp.included_pkgs_vec()));
            }
        }
    }
    // Check enum variant or static type-method prefix like `subpkg.Color.Red` -> `Color.Red`
    let parts: Vec<&str> = full.split('.').collect();
    if parts.len() >= 3 {
        for split in (1..parts.len() - 1).rev() {
            let ns = parts[..split].join(".");
            let ty_name = parts[split];
            if let Some(exp) = bindings.namespaces.get(&ns) {
                if let Some(actual_ty) = exp.pub_symbols.get(ty_name) {
                    let rest = parts[split + 1..].join(".");
                    return Some((format!("{}.{}", actual_ty, rest), exp.pkgs_for_symbol(ty_name)));
                }
            }
        }
    }
    None
}

fn rewrite_type_bindings(
    ty: &mut TypeExpr,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
) {
    match ty {
        TypeExpr::Named { name, args, span, .. } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, *span, pkgs);
            }
            for a in args {
                rewrite_type_bindings(a, bindings, vis);
            }
        }
        TypeExpr::Dyn { interface, args, span } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(interface, bindings) {
                *interface = resolved;
                record_qualified_span(vis, *span, pkgs);
            }
            for a in args {
                rewrite_type_bindings(a, bindings, vis);
            }
        }
        TypeExpr::Tuple(es, _) => {
            for e in es {
                rewrite_type_bindings(e, bindings, vis);
            }
        }
        TypeExpr::Fn { params, ret, .. } => {
            for p in params {
                rewrite_type_bindings(p, bindings, vis);
            }
            if let Some(r) = ret {
                rewrite_type_bindings(r, bindings, vis);
            }
        }
        TypeExpr::Array { elem, .. } => rewrite_type_bindings(elem, bindings, vis),
    }
}

fn collect_pattern_bindings(pat: &Pattern, out: &mut BTreeSet<String>) {
    match pat {
        Pattern::Ident(s, _) => {
            out.insert(s.clone());
        }
        Pattern::Variant { binding: Some(b), .. } if b != "_" => {
            out.insert(b.clone());
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_pattern_bindings(p, out);
            }
        }
        _ => {}
    }
}

fn rewrite_pattern_bindings(
    pat: &mut Pattern,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
) {
    match pat {
        Pattern::Variant { name, span, .. } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, *span, pkgs);
            }
        }
        Pattern::VariantMulti { name, patterns, span } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, *span, pkgs);
            }
            for p in patterns {
                rewrite_pattern_bindings(p, bindings, vis);
            }
        }
        Pattern::Tuple(ps, _) => {
            for p in ps {
                rewrite_pattern_bindings(p, bindings, vis);
            }
        }
        _ => {}
    }
}

fn resolve_attr_name_only(raw: &str, bindings: &LocalBindings) -> Option<String> {
    if let Some((ns, member)) = raw.rsplit_once('.') {
        if let Some(dep_exp) = bindings.namespaces.get(ns) {
            if let Some(canon) = dep_exp.pub_attrs.get(member) {
                return Some(canon.clone());
            }
        }
    } else if let Some(canon) = bindings.direct_attrs.get(raw) {
        return Some(canon.clone());
    }
    None
}

fn rewrite_attrs(
    attrs: &mut [Attr],
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    attr_diags: &mut Vec<ComptimeDiagnostic>,
) {
    for attr in attrs {
        let orig_name = attr.name.clone();
        if let Some((ns, member)) = orig_name.rsplit_once('.') {
            if let Some(dep_exp) = bindings.namespaces.get(ns) {
                if let Some(canon) = dep_exp.pub_attrs.get(member) {
                    if attr.source_name.is_none() {
                        attr.source_name = Some(orig_name.clone());
                    }
                    attr.name = canon.clone();
                    record_qualified_span(vis, attr.span, dep_exp.pkgs_for_symbol(member));
                } else if dep_exp.all_attrs.contains(member) {
                    attr_diags.push(ComptimeDiagnostic {
                        code: "E0105".into(),
                        message: format!(
                            "attribute `@{}` is private in module `{}` (mark it `pub attr` to export)",
                            orig_name, ns
                        ),
                        span: attr.span,
                        notes: vec![],
                    });
                } else if !crate::is_builtin_attr_name(&orig_name) {
                    let available: Vec<String> = dep_exp.pub_attrs.keys().cloned().collect();
                    let note = if available.is_empty() {
                        format!("module `{}` exports no attributes", ns)
                    } else {
                        format!("available attributes in `{}`: {}", ns, available.join(", "))
                    };
                    attr_diags.push(ComptimeDiagnostic {
                        code: "E0216".into(),
                        message: format!(
                            "unknown attribute `@{}`: module `{}` does not export attribute `{}`",
                            orig_name, ns, member
                        ),
                        span: attr.span,
                        notes: vec![note],
                    });
                }
            }
        } else if let Some(canon) = bindings.direct_attrs.get(&orig_name) {
            if attr.source_name.is_none() {
                attr.source_name = Some(orig_name);
            }
            attr.name = canon.clone();
        }
    }
}

fn rewrite_item_bindings(
    item: &mut Item,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    attr_diags: &mut Vec<ComptimeDiagnostic>,
) {
    let empty_locals = BTreeSet::new();
    match item {
        Item::Fn(f) => rewrite_fn_bindings(f, bindings, vis, attr_diags),
        Item::ExternFn(ef) => {
            rewrite_attrs(&mut ef.attrs, bindings, vis, attr_diags);
            for p in &mut ef.params {
                rewrite_type_bindings(&mut p.ty, bindings, vis);
            }
            if let Some(rt) = &mut ef.ret_ty {
                rewrite_type_bindings(rt, bindings, vis);
            }
        }
        Item::TypeAlias(ta) => {
            rewrite_attrs(&mut ta.attrs, bindings, vis, attr_diags);
            rewrite_type_bindings(&mut ta.base, bindings, vis);
            if let Some(p) = &mut ta.predicate {
                let mut locals = BTreeSet::from(["self".to_string()]);
                for tp in &ta.type_params {
                    locals.insert(tp.clone());
                }
                rewrite_expr_bindings(p, bindings, vis, &locals);
            }
        }
        Item::Record(r) => {
            rewrite_attrs(&mut r.attrs, bindings, vis, attr_diags);
            rewrite_type_param_bounds(&mut r.type_param_bounds, bindings);
            let mut field_locals = BTreeSet::from(["self".to_string()]);
            for f in &r.fields {
                field_locals.insert(f.name.clone());
            }
            for f in &mut r.fields {
                rewrite_attrs(&mut f.attrs, bindings, vis, attr_diags);
                rewrite_type_bindings(&mut f.ty, bindings, vis);
                if let Some(p) = &mut f.predicate {
                    rewrite_expr_bindings(p, bindings, vis, &field_locals);
                }
                if let Some(d) = &mut f.default {
                    rewrite_expr_bindings(d, bindings, vis, &empty_locals);
                }
            }
            for w in &mut r.where_clauses {
                rewrite_expr_bindings(w, bindings, vis, &field_locals);
            }
        }
        Item::Enum(e) => {
            rewrite_attrs(&mut e.attrs, bindings, vis, attr_diags);
            rewrite_type_param_bounds(&mut e.type_param_bounds, bindings);
            for v in &mut e.variants {
                for p in &mut v.fields {
                    rewrite_type_bindings(&mut p.ty, bindings, vis);
                }
            }
        }
        Item::Union(u) => {
            rewrite_attrs(&mut u.attrs, bindings, vis, attr_diags);
            for f in &mut u.fields {
                rewrite_type_bindings(&mut f.ty, bindings, vis);
            }
        }
        Item::Bitfield(b) => {
            rewrite_attrs(&mut b.attrs, bindings, vis, attr_diags);
        }
        Item::Interface(iface) => {
            rewrite_attrs(&mut iface.attrs, bindings, vis, attr_diags);
            rewrite_type_param_bounds(&mut iface.type_param_bounds, bindings);
            for m in &mut iface.methods {
                rewrite_attrs(&mut m.attrs, bindings, vis, attr_diags);
                rewrite_type_param_bounds(&mut m.type_param_bounds, bindings);
                let mut locals = BTreeSet::new();
                for p in &mut m.params {
                    rewrite_type_bindings(&mut p.ty, bindings, vis);
                    if let Some(def) = &mut p.default {
                        rewrite_expr_bindings(def, bindings, vis, &empty_locals);
                    }
                    locals.insert(p.name.clone());
                }
                if let Some(rt) = &mut m.ret_ty {
                    rewrite_type_bindings(rt, bindings, vis);
                }
                if let Some(b) = &mut m.default_body {
                    rewrite_block_bindings(b, bindings, vis, &locals);
                }
            }
        }
        Item::Impl(imp) => {
            rewrite_attrs(&mut imp.attrs, bindings, vis, attr_diags);
            rewrite_type_param_bounds(&mut imp.type_param_bounds, bindings);
            if let Some(i) = &mut imp.interface {
                rewrite_type_bindings(i, bindings, vis);
            }
            rewrite_type_bindings(&mut imp.target_ty, bindings, vis);
            for (_, ty) in &mut imp.assoc_bindings {
                rewrite_type_bindings(ty, bindings, vis);
            }
            for m in &mut imp.methods {
                rewrite_fn_bindings(m, bindings, vis, attr_diags);
            }
        }
        Item::Const(c) => {
            rewrite_attrs(&mut c.attrs, bindings, vis, attr_diags);
            rewrite_type_bindings(&mut c.ty, bindings, vis);
            rewrite_expr_bindings(&mut c.value, bindings, vis, &empty_locals);
        }
        Item::ComptimeBlock(b) => rewrite_block_bindings(b, bindings, vis, &empty_locals),
        Item::Macro(m) => {
            rewrite_attrs(&mut m.attrs, bindings, vis, attr_diags);
            let locals: BTreeSet<String> = m.params.iter().cloned().collect();
            rewrite_expr_bindings(&mut m.body, bindings, vis, &locals);
        }
        Item::AttrDecl(a) => {
            rewrite_attrs(&mut a.attrs, bindings, vis, attr_diags);
        }
        Item::MacroCall { args, .. } => {
            for a in args {
                rewrite_expr_bindings(a, bindings, vis, &empty_locals);
            }
        }
        _ => {}
    }
}

fn rewrite_type_param_bounds(
    bounds: &mut BTreeMap<String, Vec<String>>,
    bindings: &LocalBindings,
) {
    for blist in bounds.values_mut() {
        for b in blist.iter_mut() {
            if let Some((resolved, _)) = resolve_qualified_symbol(b, bindings) {
                *b = resolved;
            }
        }
    }
}

fn rewrite_fn_bindings(
    f: &mut FnDecl,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    attr_diags: &mut Vec<ComptimeDiagnostic>,
) {
    rewrite_attrs(&mut f.attrs, bindings, vis, attr_diags);
    rewrite_type_param_bounds(&mut f.type_param_bounds, bindings);
    let mut locals = BTreeSet::new();
    for p in &mut f.params {
        rewrite_type_bindings(&mut p.ty, bindings, vis);
        if let Some(pr) = &mut p.predicate {
            let mut pl = locals.clone();
            pl.insert("self".into());
            pl.insert(p.name.clone());
            rewrite_expr_bindings(pr, bindings, vis, &pl);
        }
        if let Some(def) = &mut p.default {
            rewrite_expr_bindings(def, bindings, vis, &locals);
        }
        locals.insert(p.name.clone());
    }
    if let Some(rt) = &mut f.ret_ty {
        rewrite_type_bindings(rt, bindings, vis);
    }
    for r in &mut f.requires {
        rewrite_expr_bindings(r, bindings, vis, &locals);
    }
    let mut ensures_locals = locals.clone();
    ensures_locals.insert("result".into());
    for e in &mut f.ensures {
        rewrite_expr_bindings(e, bindings, vis, &ensures_locals);
    }
    rewrite_block_bindings(&mut f.body, bindings, vis, &locals);
}

fn rewrite_block_bindings(
    blk: &mut Block,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    outer_locals: &BTreeSet<String>,
) {
    let mut locals = outer_locals.clone();
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { name, ty, value, .. } => {
                if let Some(t) = ty {
                    rewrite_type_bindings(t, bindings, vis);
                }
                rewrite_expr_bindings(value, bindings, vis, &locals);
                locals.insert(name.clone());
            }
            Stmt::LetTuple { names, ty, value, .. } => {
                if let Some(t) = ty {
                    rewrite_type_bindings(t, bindings, vis);
                }
                rewrite_expr_bindings(value, bindings, vis, &locals);
                for n in names {
                    locals.insert(n.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                rewrite_expr_bindings(target, bindings, vis, &locals);
                rewrite_expr_bindings(value, bindings, vis, &locals);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => rewrite_expr_bindings(e, bindings, vis, &locals),
            Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                rewrite_block_bindings(body, bindings, vis, &locals)
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                rewrite_expr_bindings(cond, bindings, vis, &locals);
                for inv in invariants {
                    rewrite_expr_bindings(inv, bindings, vis, &locals);
                }
                if let Some(dec) = decreases {
                    rewrite_expr_bindings(dec, bindings, vis, &locals);
                }
                rewrite_block_bindings(body, bindings, vis, &locals);
            }
            Stmt::For { binding, iter, body, .. } => {
                rewrite_expr_bindings(iter, bindings, vis, &locals);
                let mut inner = locals.clone();
                match binding {
                    ForBinding::Ident(v) => {
                        inner.insert(v.clone());
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            inner.insert(v.clone());
                        }
                    }
                }
                rewrite_block_bindings(body, bindings, vis, &inner);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        rewrite_expr_bindings(t, bindings, vis, &locals);
    }
}

fn flatten_field_chain(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, field } => {
            let mut p = flatten_field_chain(target)?;
            p.push('.');
            p.push_str(field);
            Some(p)
        }
        _ => None,
    }
}

fn rewrite_expr_bindings(
    expr: &mut Expr,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    locals: &BTreeSet<String>,
) {
    // First try full dotted-chain namespace resolution (e.g. `subpkg.add` or `pkg.subpkg.add`),
    // UNLESS the root identifier is shadowed by a local variable/parameter (e.g. `text.trim()`).
    if matches!(&expr.kind, ExprKind::Field { .. }) {
        if let Some(full) = flatten_field_chain(expr) {
            let root_ident = full.split('.').next().unwrap_or("");
            if !locals.contains(root_ident) {
                if let Some((resolved, pkgs)) = resolve_qualified_symbol(&full, bindings) {
                    record_qualified_span(vis, expr.span, pkgs);
                    if let Some((head, tail)) = resolved.split_once('.') {
                        expr.kind = ExprKind::Field {
                            target: Box::new(Expr {
                                kind: ExprKind::Ident(head.to_string()),
                                span: expr.span,
                            }),
                            field: tail.to_string(),
                        };
                    } else {
                        expr.kind = ExprKind::Ident(resolved);
                    }
                    return;
                }
            }
        }
    }
    match &mut expr.kind {
        ExprKind::Ident(s) => {
            if !locals.contains(s.as_str()) {
                if let Some((mapped, pkgs)) = bindings.direct_aliases.get(s.as_str()) {
                    *s = mapped.clone();
                    record_qualified_span(vis, expr.span, pkgs.clone());
                }
            }
        }
        ExprKind::Field { target, .. } => {
            rewrite_expr_bindings(target, bindings, vis, locals);
        }
        ExprKind::GenericInst { expr: inner, type_args } => {
            rewrite_expr_bindings(inner, bindings, vis, locals);
            for ta in type_args {
                rewrite_type_bindings(ta, bindings, vis);
            }
        }
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "attr_id" && args.len() == 1 {
                    if let Some(raw) = flatten_field_chain(&args[0].value) {
                        if let Some(canon) = resolve_attr_name_only(&raw, bindings) {
                            expr.kind = ExprKind::Str(canon);
                            return;
                        }
                    }
                }
            }
            rewrite_expr_bindings(callee, bindings, vis, locals);
            for a in args {
                rewrite_expr_bindings(&mut a.value, bindings, vis, locals);
            }
        }
        ExprKind::MacroCall { name, args } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, expr.span, pkgs);
            }
            for a in args {
                rewrite_expr_bindings(a, bindings, vis, locals);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            rewrite_expr_bindings(left, bindings, vis, locals);
            rewrite_expr_bindings(right, bindings, vis, locals);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Try(inner)
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. } => {
            rewrite_expr_bindings(inner, bindings, vis, locals);
        }
        ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
            rewrite_expr_bindings(inner, bindings, vis, locals);
            rewrite_type_bindings(ty, bindings, vis);
        }
        ExprKind::Range { start, end } => {
            rewrite_expr_bindings(start, bindings, vis, locals);
            rewrite_expr_bindings(end, bindings, vis, locals);
        }
        ExprKind::Lambda { params, ret_ty, body } => {
            let mut inner = locals.clone();
            for p in params {
                if let Some(t) = &mut p.ty {
                    rewrite_type_bindings(t, bindings, vis);
                }
                inner.insert(p.name.clone());
            }
            if let Some(rt) = ret_ty {
                rewrite_type_bindings(rt, bindings, vis);
            }
            rewrite_expr_bindings(body, bindings, vis, &inner);
        }
        ExprKind::Index { target, index } => {
            rewrite_expr_bindings(target, bindings, vis, locals);
            rewrite_expr_bindings(index, bindings, vis, locals);
        }
        ExprKind::RecordLit { name, fields, .. } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, expr.span, pkgs);
            }
            for (_, v) in fields {
                rewrite_expr_bindings(v, bindings, vis, locals);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                rewrite_expr_bindings(e, bindings, vis, locals);
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        }
        | ExprKind::ComptimeIf {
            cond,
            then_block,
            else_branch,
        } => {
            rewrite_expr_bindings(cond, bindings, vis, locals);
            rewrite_block_bindings(then_block, bindings, vis, locals);
            if let Some(eb) = else_branch {
                rewrite_expr_bindings(eb, bindings, vis, locals);
            }
        }
        ExprKind::ComptimeFor { binding, iter, body, .. } => {
            rewrite_expr_bindings(iter, bindings, vis, locals);
            let mut inner = locals.clone();
            inner.insert(binding.clone());
            rewrite_block_bindings(body, bindings, vis, &inner);
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_expr_bindings(scrutinee, bindings, vis, locals);
            for a in arms {
                let mut arm_locals = locals.clone();
                for p in &mut a.patterns {
                    rewrite_pattern_bindings(p, bindings, vis);
                    collect_pattern_bindings(p, &mut arm_locals);
                }
                if let Some(g) = &mut a.guard {
                    rewrite_expr_bindings(g, bindings, vis, &arm_locals);
                }
                rewrite_expr_bindings(&mut a.body, bindings, vis, &arm_locals);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            rewrite_block_bindings(b, bindings, vis, locals)
        }
        _ => {}
    }
}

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

fn is_package_asset_file(fname: &str) -> bool {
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

fn collect_pkg_files(root: &Path, cur: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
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

fn git_head_commit(dir: &Path) -> Option<String> {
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

fn resolve_locked_graph(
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

fn resolve_locked_graph_inner(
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

/// Verifies that the current package tree matches `taut.lock` SHA-256 digests (Fail-Closed).
pub fn verify_lockfile(pkg_dir: &Path) -> Result<usize, String> {
    let lock_path = pkg_dir.join("taut.lock");
    let existing = fs::read_to_string(&lock_path)
        .map_err(|_| format!("`{}` not found; run `taut pkg lock` first", lock_path.display()))?;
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
    fn render(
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

fn url_leaks_secret(raw: &str) -> bool {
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

fn parse_semver_triple(v: &str) -> Option<(u64, u64, u64)> {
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

fn sanitize_slug(s: &str) -> String {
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

fn write_credentials_map(map: &BTreeMap<String, String>) -> Result<PathBuf, String> {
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

fn extract_url_host(url: &str) -> Option<String> {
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

fn copy_tree_recursive(src: &Path, dst: &Path) -> Result<(), String> {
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

fn base64_encode_bytes(input: &[u8]) -> String {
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

fn base64_decode_str(input: &str) -> Result<Vec<u8>, String> {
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

fn resolve_registry_endpoint(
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

fn fetch_registry_package(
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
