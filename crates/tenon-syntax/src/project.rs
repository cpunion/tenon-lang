use crate::ast::*;
use crate::parser::parse_with_file_id;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Compilation mode controlling test file (`*_test.tn`) & `test fn` inclusion (Loom-aligned).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadMode {
    /// Production build/run/check: excludes `*_test.tn` files and strips `test fn` items.
    Production,
    /// Test execution: includes `*_test.tn` and `test fn` items for the root package only;
    /// all imported dependency packages are still loaded strictly in `Production` mode.
    Test,
}

#[derive(Debug, Clone, Default)]
pub struct DepSpec {
    pub path: String,
    pub git: Option<String>,
    pub rev: Option<String>,
    pub version: Option<String>,
    pub registry: Option<String>,
    pub configuration: BTreeMap<String, String>,
}

/// Parsed `tenon.toml` module manifest (Loom-style minimal TOML without external crates).
#[derive(Debug, Clone, Default)]
pub struct TenonManifest {
    pub name: String,
    pub version: String,
    pub root_dir: PathBuf,
    pub dependencies: BTreeMap<String, DepSpec>,
    pub configuration: BTreeMap<String, String>,
}

impl TenonManifest {
    pub fn parse(src: &str, root_dir: PathBuf) -> Result<Self, String> {
        let mut manifest = TenonManifest {
            root_dir,
            ..Default::default()
        };
        enum Section {
            Root,
            Module,
            Configuration,
            Dep(String),
            DepConfig(String),
        }
        let mut sec = Section::Root;
        for (idx, raw_line) in src.lines().enumerate() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let header = line[1..line.len() - 1].trim();
                if header == "module" || header == "package" {
                    sec = Section::Module;
                } else if header == "configuration" || header == "config" {
                    sec = Section::Configuration;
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
                return Err(format!("tenon.toml:{}: expected `key = value`", idx + 1));
            };
            let key = k.trim();
            let val = unquote_toml_str(v_raw.trim());
            match &sec {
                Section::Module => match key {
                    "name" => manifest.name = val,
                    "version" => manifest.version = val,
                    _ => {}
                },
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
        let toml_path = dir.join("tenon.toml");
        if !toml_path.is_file() {
            return Ok(None);
        }
        let src = fs::read_to_string(&toml_path)
            .map_err(|e| format!("failed to read `{}`: {}", toml_path.display(), e))?;
        let canon_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        Ok(Some(Self::parse(&src, canon_dir)?))
    }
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

/// Walk upward from `start` to find the nearest enclosing `tenon.toml` module manifest.
pub fn find_enclosing_manifest(start: &Path) -> Result<Option<TenonManifest>, String> {
    let base = if start.is_file() {
        start.parent().unwrap_or_else(|| Path::new("."))
    } else {
        start
    };
    let mut cur = fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf());
    for _ in 0..16 {
        if let Some(m) = TenonManifest::load_from_dir(&cur)? {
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
        .is_some_and(|n| n.ends_with("_test.tn"))
}

/// Discover all Tenon package directories recursively under `root`, stopping at nested
/// `tenon.toml` module boundaries (and ignoring `.git`, `target`, `node_modules`, hidden dirs),
/// matching Loom's `test_packages` discovery model.
pub fn discover_test_packages(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    discover_packages_rec(root, true, &mut out)?;
    out.sort();
    Ok(out)
}

fn discover_packages_rec(dir: &Path, is_root: bool, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if !dir.is_dir() {
        if dir.is_file() && dir.extension().and_then(|e| e.to_str()) == Some("tn") {
            out.push(dir.to_path_buf());
        }
        return Ok(());
    }
    if !is_root && dir.join("tenon.toml").is_file() {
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
        if path.is_file() && name.ends_with(".tn") {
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
    stem: String,
    /// Publicly exported symbol name -> actual lowered/resolved symbol name in merged `Program`.
    pub_symbols: BTreeMap<String, String>,
    /// All top-level symbol names defined in this package (pub + private) for clearer diagnostics.
    all_symbols: BTreeSet<String>,
}

/// Per-file namespace bindings created by its `import` statements.
#[derive(Debug, Clone, Default)]
struct LocalBindings {
    /// Namespace alias (e.g. `math` from `import demo.math` or `m` from `import demo.math as m`)
    /// -> `(stem, pub_symbol_map, all_symbols)`
    namespaces: BTreeMap<String, PackageExports>,
    /// Direct unqualified symbol aliases (from `import pkg.{A as B}` or collision-mangled imports):
    /// local_name -> target_name
    direct_aliases: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum PackageKey {
    Dir(PathBuf),
    File(PathBuf),
}

struct ProjectLoader {
    visited: BTreeMap<PackageKey, PackageExports>,
    loading: BTreeSet<PackageKey>,
    loaded_files: BTreeSet<PathBuf>,
    source_files: Vec<String>,
    file_packages: Vec<u32>,
    test_file_ids: Vec<u32>,
    next_package_id: u32,
    /// Tracks already-claimed global item names in `out_items` so two distinct packages defining
    /// the same top-level `fn`/`const` name don't collide at codegen time.
    global_fn_const_names: BTreeSet<String>,
    out_items: Vec<Item>,
    build_config: BTreeMap<String, String>,
    file_overlays: BTreeMap<PathBuf, String>,
}

/// Load a `.tn` file OR a Tenon package directory in `Production` or `Test` mode, resolving all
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
    let mut build_config = manifest
        .as_ref()
        .map(|m| m.configuration.clone())
        .unwrap_or_default();
    for (k, v) in extra_config {
        build_config.insert(k.clone(), v.clone());
    }
    let mut canon_overlays = BTreeMap::new();
    for (p, text) in overlays {
        let cp = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        canon_overlays.insert(cp, text.clone());
    }

    let mut loader = ProjectLoader {
        visited: BTreeMap::new(),
        loading: BTreeSet::new(),
        loaded_files: BTreeSet::new(),
        source_files: vec!["<inline>".to_string()],
        file_packages: vec![0],
        test_file_ids: Vec::new(),
        next_package_id: 1,
        global_fn_const_names: BTreeSet::new(),
        out_items: Vec::new(),
        build_config,
        file_overlays: canon_overlays,
    };

    if entry.is_dir() {
        let canon = fs::canonicalize(entry).unwrap_or_else(|_| entry.to_path_buf());
        loader.load_dir_package(&canon, mode, manifest.as_ref(), true)?;
    } else {
        let canon = fs::canonicalize(entry).unwrap_or_else(|_| entry.to_path_buf());
        let parent = canon.parent().unwrap_or_else(|| Path::new("."));
        // If this file sits inside a `tenon.toml`-governed package directory (or is a `*_test.tn`
        // file in a directory with sibling production `.tn` files), load the whole package directory
        // so sibling files share private declarations (Loom directory-as-package semantics!).
        let has_manifest_in_parent = manifest.is_some();
        let is_test_entry = mode == LoadMode::Test && is_test_source_file(&canon);
        if has_manifest_in_parent || is_test_entry {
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
        build_config: loader.build_config,
        comptime_items: Vec::new(),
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
        manifest: Option<&TenonManifest>,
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
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("tn") {
                let is_test_file = is_test_source_file(&p);
                if is_test_file && mode != LoadMode::Test {
                    continue;
                }
                files.push(p);
            }
        }
        // Sort production files before `*_test.tn` files for deterministic order!
        files.sort_by(|a, b| {
            let at = is_test_source_file(a);
            let bt = is_test_source_file(b);
            at.cmp(&bt).then_with(|| a.cmp(b))
        });

        if files.is_empty() {
            self.loading.remove(&key);
            return Err(format!("no `.tn` files found in package `{}`", dir.display()));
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
        manifest: Option<&TenonManifest>,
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
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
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
        manifest: Option<&TenonManifest>,
        is_root: bool,
    ) -> Result<PackageExports, String> {
        // Phase 1: parse all files in this package and collect imports + local items per file.
        struct ParsedFile {
            path: PathBuf,
            is_test: bool,
            imports: Vec<(String, Option<String>, ImportKind, crate::span::Span)>,
            items: Vec<Item>,
        }
        let mut parsed_files = Vec::new();
        for fpath in files {
            let canon = fs::canonicalize(fpath).unwrap_or_else(|_| fpath.to_path_buf());
            if !self.loaded_files.insert(canon.clone()) {
                continue;
            }
            let file_id = self.source_files.len() as u32;
            self.source_files.push(canon.to_string_lossy().into_owned());
            self.file_packages.push(pkg_id);
            let is_test = is_test_source_file(&canon);
            if is_test {
                self.test_file_ids.push(file_id);
            }
            let src = if let Some(ov) = self.file_overlays.get(&canon) {
                ov.clone()
            } else {
                fs::read_to_string(&canon)
                    .map_err(|e| format!("failed to read `{}`: {}", canon.display(), e))?
            };
            let prog = parse_with_file_id(&src, file_id)
                .map_err(|e| format!("{}: {}", canon.display(), e))?;

            let mut imports = Vec::new();
            let mut local_items = Vec::new();
            for item in prog.items {
                match item {
                    Item::Import {
                        path,
                        alias,
                        kind,
                        span,
                    } => {
                        let k = kind.unwrap_or_else(|| ImportKind::FilePath(path.clone()));
                        imports.push((path, alias, k, span));
                    }
                    Item::Fn(ref f) if f.is_test && mode != LoadMode::Test => {
                        // Production build strips inline `test fn` declarations!
                    }
                    other => local_items.push(other),
                }
            }
            parsed_files.push(ParsedFile {
                path: canon,
                is_test,
                imports,
                items: local_items,
            });
        }

        // Phase 2: resolve & load all imported dependency packages (ALWAYS in Production mode!)
        let mut file_bindings: Vec<LocalBindings> = Vec::with_capacity(parsed_files.len());
        for pf in &parsed_files {
            let mut bindings = LocalBindings::default();
            for (raw_path, alias, kind, _span) in &pf.imports {
                match kind {
                    ImportKind::FilePath(rel) => {
                        let target = resolve_legacy_import_path(&pf.path, rel)?;
                        let target_canon =
                            fs::canonicalize(&target).unwrap_or_else(|_| target.clone());
                        let dep_exp = self.load_single_file(
                            &target_canon,
                            LoadMode::Production,
                            manifest,
                            false,
                        )?;
                        if let Some(a) = alias {
                            bindings.namespaces.insert(a.clone(), dep_exp);
                        }
                    }
                    ImportKind::Package(segments) => {
                        let resolved = resolve_dotted_import(
                            &pf.path,
                            pkg_dir,
                            segments,
                            manifest,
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
                                let ns = alias
                                    .clone()
                                    .unwrap_or_else(|| segments.last().cloned().unwrap_or_default());
                                bindings.namespaces.insert(ns, dep_exp.clone());
                                if segments.len() > 1 {
                                    bindings.namespaces.insert(segments.join("."), dep_exp);
                                }
                            }
                            ResolvedImportTarget::File(f) => {
                                let dep_exp = self.load_single_file(
                                    &f,
                                    LoadMode::Production,
                                    manifest,
                                    false,
                                )?;
                                let ns = alias
                                    .clone()
                                    .unwrap_or_else(|| segments.last().cloned().unwrap_or_default());
                                bindings.namespaces.insert(ns, dep_exp.clone());
                                if segments.len() > 1 {
                                    bindings.namespaces.insert(segments.join("."), dep_exp);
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
                                let local_name = alias.clone().unwrap_or_else(|| item.clone());
                                if local_name != target_sym {
                                    bindings.direct_aliases.insert(local_name, target_sym);
                                }
                                let pkg_ns = segments[..segments.len() - 1].join(".");
                                if !pkg_ns.is_empty() {
                                    bindings.namespaces.insert(pkg_ns, dep_exp.clone());
                                }
                                if segments.len() >= 2 {
                                    bindings
                                        .namespaces
                                        .insert(segments[segments.len() - 2].clone(), dep_exp);
                                }
                            }
                            ResolvedImportTarget::ItemInFile { file: f, item } => {
                                let dep_exp = self.load_single_file(
                                    &f,
                                    LoadMode::Production,
                                    manifest,
                                    false,
                                )?;
                                let target_sym = resolve_imported_item(&dep_exp, &item, raw_path)?;
                                let local_name = alias.clone().unwrap_or_else(|| item.clone());
                                if local_name != target_sym {
                                    bindings.direct_aliases.insert(local_name, target_sym);
                                }
                                let pkg_ns = segments[..segments.len() - 1].join(".");
                                if !pkg_ns.is_empty() {
                                    bindings.namespaces.insert(pkg_ns, dep_exp.clone());
                                }
                                if segments.len() >= 2 {
                                    bindings
                                        .namespaces
                                        .insert(segments[segments.len() - 2].clone(), dep_exp);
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
                            false,
                        )?;
                        let dep_exp = match resolved {
                            ResolvedImportTarget::Dir(d) => self.load_dir_package(
                                &d,
                                LoadMode::Production,
                                manifest,
                                false,
                            )?,
                            ResolvedImportTarget::File(f) => self.load_single_file(
                                &f,
                                LoadMode::Production,
                                manifest,
                                false,
                            )?,
                            _ => {
                                return Err(format!(
                                    "wildcard import `{}.*` must target a package",
                                    segments.join(".")
                                ));
                            }
                        };
                        for (orig, actual) in &dep_exp.pub_symbols {
                            if orig != actual {
                                bindings.direct_aliases.insert(orig.clone(), actual.clone());
                            }
                        }
                    }
                    ImportKind::Selective { segments, names } => {
                        let resolved = resolve_dotted_import(
                            &pf.path,
                            pkg_dir,
                            segments,
                            manifest,
                            false,
                        )?;
                        let dep_exp = match resolved {
                            ResolvedImportTarget::Dir(d) => self.load_dir_package(
                                &d,
                                LoadMode::Production,
                                manifest,
                                false,
                            )?,
                            ResolvedImportTarget::File(f) => self.load_single_file(
                                &f,
                                LoadMode::Production,
                                manifest,
                                false,
                            )?,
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
                            let local_name = named
                                .alias
                                .clone()
                                .unwrap_or_else(|| named.name.clone());
                            if local_name != target_sym {
                                bindings.direct_aliases.insert(local_name, target_sym);
                            }
                        }
                    }
                }
            }
            file_bindings.push(bindings);
        }

        // Phase 3: check for function/const name collisions against already-loaded packages.
        // If a non-root dependency defines a `fn` or `const` whose name is already claimed in
        // `global_fn_const_names` (e.g. `codec.answer` vs `other.answer`, or two private `helper`s),
        // cleanly alpha-rename it inside this package to `__p{pkg_id}__{name}`!
        let mut pkg_renames: BTreeMap<String, String> = BTreeMap::new();
        let mut exports = PackageExports {
            package_id: pkg_id,
            stem: stem.to_string(),
            pub_symbols: BTreeMap::new(),
            all_symbols: BTreeSet::new(),
        };

        for pf in &parsed_files {
            for item in &pf.items {
                match item {
                    Item::Fn(f) => {
                        exports.all_symbols.insert(f.name.clone());
                        let actual = if !is_root
                            && f.name != "main"
                            && !f.is_test
                            && self.global_fn_const_names.contains(&f.name)
                        {
                            let mangled = format!("__p{}__{}", pkg_id, f.name);
                            pkg_renames.insert(f.name.clone(), mangled.clone());
                            mangled
                        } else {
                            f.name.clone()
                        };
                        self.global_fn_const_names.insert(actual.clone());
                        if f.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(f.name.clone(), actual);
                        }
                    }
                    Item::Const(c) => {
                        exports.all_symbols.insert(c.name.clone());
                        let actual = if !is_root && self.global_fn_const_names.contains(&c.name) {
                            let mangled = format!("__p{}__{}", pkg_id, c.name);
                            pkg_renames.insert(c.name.clone(), mangled.clone());
                            mangled
                        } else {
                            c.name.clone()
                        };
                        self.global_fn_const_names.insert(actual.clone());
                        if c.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(c.name.clone(), actual);
                        }
                    }
                    Item::ExternFn(ef) => {
                        exports.all_symbols.insert(ef.name.clone());
                        if ef.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(ef.name.clone(), ef.name.clone());
                        }
                    }
                    Item::Record(r) => {
                        exports.all_symbols.insert(r.name.clone());
                        if r.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(r.name.clone(), r.name.clone());
                        }
                    }
                    Item::Enum(e) => {
                        exports.all_symbols.insert(e.name.clone());
                        if e.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(e.name.clone(), e.name.clone());
                        }
                    }
                    Item::Bitfield(b) => {
                        exports.all_symbols.insert(b.name.clone());
                        if b.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(b.name.clone(), b.name.clone());
                        }
                    }
                    Item::Union(u) => {
                        exports.all_symbols.insert(u.name.clone());
                        if u.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(u.name.clone(), u.name.clone());
                        }
                    }
                    Item::TypeAlias(t) => {
                        exports.all_symbols.insert(t.name.clone());
                        if t.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(t.name.clone(), t.name.clone());
                        }
                    }
                    Item::Interface(i) => {
                        exports.all_symbols.insert(i.name.clone());
                        if i.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(i.name.clone(), i.name.clone());
                        }
                    }
                    Item::Macro(m) => {
                        exports.all_symbols.insert(m.name.clone());
                        if m.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(m.name.clone(), m.name.clone());
                        }
                    }
                    Item::AttrDecl(a) => {
                        exports.all_symbols.insert(a.name.clone());
                        if a.is_pub && !pf.is_test {
                            exports.pub_symbols.insert(a.name.clone(), a.name.clone());
                        }
                    }
                    _ => {}
                }
            }
        }

        // Phase 4: rewrite namespace qualifiers & local/collision aliases inside each file's items.
        for (mut pf, mut bindings) in parsed_files.into_iter().zip(file_bindings.into_iter()) {
            for (orig, mangled) in &pkg_renames {
                bindings
                    .direct_aliases
                    .entry(orig.clone())
                    .or_insert_with(|| mangled.clone());
            }
            for item in &mut pf.items {
                if let Item::Fn(f) = item {
                    if let Some(mangled) = pkg_renames.get(&f.name) {
                        f.name = mangled.clone();
                    }
                } else if let Item::Const(c) = item {
                    if let Some(mangled) = pkg_renames.get(&c.name) {
                        c.name = mangled.clone();
                    }
                }
                if !bindings.namespaces.is_empty() || !bindings.direct_aliases.is_empty() {
                    rewrite_item_bindings(item, &bindings);
                }
            }
            self.out_items.extend(pf.items);
        }

        Ok(exports)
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

fn resolve_legacy_import_path(current_file: &Path, import_rel: &str) -> Result<PathBuf, String> {
    let rel = Path::new(import_rel);
    if rel.is_absolute() && rel.exists() {
        return Ok(rel.to_path_buf());
    }
    let parent = current_file.parent().unwrap_or_else(|| Path::new("."));
    let direct = parent.join(rel);
    if direct.exists() {
        return Ok(direct);
    }
    let mut cur = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    for _ in 0..10 {
        let cand = cur.join(rel);
        if cand.exists() {
            return Ok(cand);
        }
        if !cur.pop() {
            break;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join(rel);
        if cand.exists() {
            return Ok(cand);
        }
    }
    Err(format!(
        "cannot resolve import `{}` from `{}`",
        import_rel,
        current_file.display()
    ))
}

fn find_std_root(start: &Path) -> Option<PathBuf> {
    let base = if start.is_file() {
        start.parent().unwrap_or_else(|| Path::new("."))
    } else {
        start
    };
    let mut cur = fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf());
    for _ in 0..12 {
        let cand = cur.join("std");
        if cand.is_dir() && cand.join("core").is_dir() {
            return Some(cand);
        }
        if !cur.pop() {
            break;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join("std");
        if cand.is_dir() && cand.join("core").is_dir() {
            return Some(cand);
        }
    }
    // Compile-time fallback to workspace `std/` directory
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
    // 1. Exact `.tn` file match (e.g. `std/collections/map.tn` or `demo/math.tn`)
    let as_file = p.with_extension("tn");
    if as_file.is_file() {
        return Some(ResolvedImportTarget::File(
            fs::canonicalize(&as_file).unwrap_or(as_file),
        ));
    }
    // 2. Directory package match (containing at least one `.tn` file!)
    if p.is_dir() && dir_has_tn_files(&p) {
        return Some(ResolvedImportTarget::Dir(
            fs::canonicalize(&p).unwrap_or(p),
        ));
    }
    // 3. Item-leaf match (e.g. `import std.text.contains` or `import codec.parser.answer`)
    if allow_item_leaf && !tail.is_empty() {
        let item = tail.last()?.clone();
        let parent_tail = &tail[..tail.len() - 1];
        let mut parent_p = base.to_path_buf();
        for seg in parent_tail {
            parent_p.push(seg);
        }
        let parent_file = parent_p.with_extension("tn");
        if parent_file.is_file() {
            return Some(ResolvedImportTarget::ItemInFile {
                file: fs::canonicalize(&parent_file).unwrap_or(parent_file),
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
        if p.is_file() && p.extension().and_then(|x| x.to_str()) == Some("tn") {
            return true;
        }
    }
    false
}

fn resolve_dotted_import(
    current_file: &Path,
    pkg_dir: &Path,
    segments: &[String],
    manifest: Option<&TenonManifest>,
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

    // 2. Current module root from `tenon.toml`: `<module_name>.<rest>`
    if let Some(m) = manifest {
        if !m.name.is_empty() && root_seg == &m.name {
            if let Some(res) = resolve_under_base(&m.root_dir, tail, allow_item_leaf) {
                return Ok(res);
            }
        }
        // 3. Declared dependency in `tenon.toml`: `<dep_name>.<rest>` (supports path, git, and registry deps!)
        if let Some(dep) = m.dependencies.get(root_seg) {
            if let Some(dep_base) = resolve_dep_dir(&m.root_dir, root_seg, dep) {
                let dep_canon = fs::canonicalize(&dep_base).unwrap_or(dep_base);
                if let Some(res) = resolve_under_base(&dep_canon, tail, allow_item_leaf) {
                    return Ok(res);
                }
            }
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
// AST Namespace & Selective-Import Rewriter
// =========================================================================

fn resolve_qualified_symbol(full: &str, bindings: &LocalBindings) -> Option<String> {
    if let Some(direct) = bindings.direct_aliases.get(full) {
        return Some(direct.clone());
    }
    // Try longest matching namespace prefix (supports both `subpkg.Foo` and `pkg.subpkg.Foo`)
    if let Some(dot) = full.rfind('.') {
        let prefix = &full[..dot];
        let leaf = &full[dot + 1..];
        if let Some(exp) = bindings.namespaces.get(prefix) {
            if let Some(actual) = exp.pub_symbols.get(leaf) {
                return Some(actual.clone());
            }
            let prefixed = format!("{}_{}", exp.stem, leaf);
            if let Some(actual) = exp.pub_symbols.get(&prefixed) {
                return Some(actual.clone());
            }
            if exp.all_symbols.contains(leaf) {
                // Keep leaf so verifier emits E0105 on cross-package private access!
                return Some(leaf.to_string());
            }
        }
    }
    // Check enum variant prefix like `subpkg.Color.Red` -> `Color.Red`
    let parts: Vec<&str> = full.split('.').collect();
    if parts.len() >= 3 {
        for split in (1..parts.len() - 1).rev() {
            let ns = parts[..split].join(".");
            let ty_name = parts[split];
            if let Some(exp) = bindings.namespaces.get(&ns) {
                if let Some(actual_ty) = exp.pub_symbols.get(ty_name) {
                    let rest = parts[split + 1..].join(".");
                    return Some(format!("{}.{}", actual_ty, rest));
                }
            }
        }
    }
    None
}

fn rewrite_type_bindings(ty: &mut TypeExpr, bindings: &LocalBindings) {
    match ty {
        TypeExpr::Named { name, args, .. } => {
            if let Some(resolved) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
            }
            for a in args {
                rewrite_type_bindings(a, bindings);
            }
        }
        TypeExpr::Dyn { interface, args, .. } => {
            if let Some(resolved) = resolve_qualified_symbol(interface, bindings) {
                *interface = resolved;
            }
            for a in args {
                rewrite_type_bindings(a, bindings);
            }
        }
        TypeExpr::Tuple(es, _) => {
            for e in es {
                rewrite_type_bindings(e, bindings);
            }
        }
        TypeExpr::Fn { params, ret, .. } => {
            for p in params {
                rewrite_type_bindings(p, bindings);
            }
            if let Some(r) = ret {
                rewrite_type_bindings(r, bindings);
            }
        }
        TypeExpr::Array { elem, .. } => rewrite_type_bindings(elem, bindings),
    }
}

fn rewrite_pattern_bindings(pat: &mut Pattern, bindings: &LocalBindings) {
    match pat {
        Pattern::Variant { name, .. } => {
            if let Some(resolved) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
            }
        }
        Pattern::VariantMulti { name, patterns, .. } => {
            if let Some(resolved) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
            }
            for p in patterns {
                rewrite_pattern_bindings(p, bindings);
            }
        }
        Pattern::Tuple(ps, _) => {
            for p in ps {
                rewrite_pattern_bindings(p, bindings);
            }
        }
        _ => {}
    }
}

fn rewrite_item_bindings(item: &mut Item, bindings: &LocalBindings) {
    match item {
        Item::Fn(f) => rewrite_fn_bindings(f, bindings),
        Item::ExternFn(ef) => {
            for p in &mut ef.params {
                rewrite_type_bindings(&mut p.ty, bindings);
            }
            if let Some(rt) = &mut ef.ret_ty {
                rewrite_type_bindings(rt, bindings);
            }
        }
        Item::TypeAlias(ta) => {
            rewrite_type_bindings(&mut ta.base, bindings);
            if let Some(p) = &mut ta.predicate {
                rewrite_expr_bindings(p, bindings);
            }
        }
        Item::Record(r) => {
            for f in &mut r.fields {
                rewrite_type_bindings(&mut f.ty, bindings);
                if let Some(p) = &mut f.predicate {
                    rewrite_expr_bindings(p, bindings);
                }
                if let Some(d) = &mut f.default {
                    rewrite_expr_bindings(d, bindings);
                }
            }
            for w in &mut r.where_clauses {
                rewrite_expr_bindings(w, bindings);
            }
        }
        Item::Enum(e) => {
            for v in &mut e.variants {
                for p in &mut v.fields {
                    rewrite_type_bindings(&mut p.ty, bindings);
                }
            }
        }
        Item::Union(u) => {
            for f in &mut u.fields {
                rewrite_type_bindings(&mut f.ty, bindings);
            }
        }
        Item::Interface(iface) => {
            for m in &mut iface.methods {
                for p in &mut m.params {
                    rewrite_type_bindings(&mut p.ty, bindings);
                }
                if let Some(rt) = &mut m.ret_ty {
                    rewrite_type_bindings(rt, bindings);
                }
                if let Some(b) = &mut m.default_body {
                    rewrite_block_bindings(b, bindings);
                }
            }
        }
        Item::Impl(imp) => {
            if let Some(i) = &mut imp.interface {
                rewrite_type_bindings(i, bindings);
            }
            rewrite_type_bindings(&mut imp.target_ty, bindings);
            for (_, ty) in &mut imp.assoc_bindings {
                rewrite_type_bindings(ty, bindings);
            }
            for m in &mut imp.methods {
                rewrite_fn_bindings(m, bindings);
            }
        }
        Item::Const(c) => {
            rewrite_type_bindings(&mut c.ty, bindings);
            rewrite_expr_bindings(&mut c.value, bindings);
        }
        Item::ComptimeBlock(b) => rewrite_block_bindings(b, bindings),
        Item::Macro(m) => rewrite_expr_bindings(&mut m.body, bindings),
        Item::MacroCall { args, .. } => {
            for a in args {
                rewrite_expr_bindings(a, bindings);
            }
        }
        _ => {}
    }
}

fn rewrite_fn_bindings(f: &mut FnDecl, bindings: &LocalBindings) {
    for p in &mut f.params {
        rewrite_type_bindings(&mut p.ty, bindings);
        if let Some(pr) = &mut p.predicate {
            rewrite_expr_bindings(pr, bindings);
        }
    }
    if let Some(rt) = &mut f.ret_ty {
        rewrite_type_bindings(rt, bindings);
    }
    for r in &mut f.requires {
        rewrite_expr_bindings(r, bindings);
    }
    for e in &mut f.ensures {
        rewrite_expr_bindings(e, bindings);
    }
    rewrite_block_bindings(&mut f.body, bindings);
}

fn rewrite_block_bindings(blk: &mut Block, bindings: &LocalBindings) {
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { ty, value, .. } | Stmt::LetTuple { ty, value, .. } => {
                if let Some(t) = ty {
                    rewrite_type_bindings(t, bindings);
                }
                rewrite_expr_bindings(value, bindings);
            }
            Stmt::Assign { target, value, .. } => {
                rewrite_expr_bindings(target, bindings);
                rewrite_expr_bindings(value, bindings);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => rewrite_expr_bindings(e, bindings),
            Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                rewrite_block_bindings(body, bindings)
            }
            Stmt::While { cond, body, .. } => {
                rewrite_expr_bindings(cond, bindings);
                rewrite_block_bindings(body, bindings);
            }
            Stmt::For { iter, body, .. } => {
                rewrite_expr_bindings(iter, bindings);
                rewrite_block_bindings(body, bindings);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        rewrite_expr_bindings(t, bindings);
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

fn rewrite_expr_bindings(expr: &mut Expr, bindings: &LocalBindings) {
    // First try full dotted-chain namespace resolution (e.g. `subpkg.add` or `pkg.subpkg.add`)
    if matches!(&expr.kind, ExprKind::Field { .. }) {
        if let Some(full) = flatten_field_chain(expr) {
            if let Some(resolved) = resolve_qualified_symbol(&full, bindings) {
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
    match &mut expr.kind {
        ExprKind::Ident(s) => {
            if let Some(mapped) = bindings.direct_aliases.get(s.as_str()) {
                *s = mapped.clone();
            }
        }
        ExprKind::Field { target, .. } => {
            rewrite_expr_bindings(target, bindings);
        }
        ExprKind::GenericInst { expr: inner, type_args } => {
            rewrite_expr_bindings(inner, bindings);
            for ta in type_args {
                rewrite_type_bindings(ta, bindings);
            }
        }
        ExprKind::Call { callee, args } => {
            rewrite_expr_bindings(callee, bindings);
            for a in args {
                rewrite_expr_bindings(&mut a.value, bindings);
            }
        }
        ExprKind::MacroCall { name, args } => {
            if let Some(resolved) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
            }
            for a in args {
                rewrite_expr_bindings(a, bindings);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            rewrite_expr_bindings(left, bindings);
            rewrite_expr_bindings(right, bindings);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Try(inner)
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. } => {
            rewrite_expr_bindings(inner, bindings);
        }
        ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
            rewrite_expr_bindings(inner, bindings);
            rewrite_type_bindings(ty, bindings);
        }
        ExprKind::Range { start, end } => {
            rewrite_expr_bindings(start, bindings);
            rewrite_expr_bindings(end, bindings);
        }
        ExprKind::Lambda { params, ret_ty, body } => {
            for p in params {
                if let Some(t) = &mut p.ty {
                    rewrite_type_bindings(t, bindings);
                }
            }
            if let Some(rt) = ret_ty {
                rewrite_type_bindings(rt, bindings);
            }
            rewrite_expr_bindings(body, bindings);
        }
        ExprKind::Index { target, index } => {
            rewrite_expr_bindings(target, bindings);
            rewrite_expr_bindings(index, bindings);
        }
        ExprKind::RecordLit { name, fields, .. } => {
            if let Some(resolved) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
            }
            for (_, v) in fields {
                rewrite_expr_bindings(v, bindings);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                rewrite_expr_bindings(e, bindings);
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
            rewrite_expr_bindings(cond, bindings);
            rewrite_block_bindings(then_block, bindings);
            if let Some(eb) = else_branch {
                rewrite_expr_bindings(eb, bindings);
            }
        }
        ExprKind::ComptimeFor { iter, body, .. } => {
            rewrite_expr_bindings(iter, bindings);
            rewrite_block_bindings(body, bindings);
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_expr_bindings(scrutinee, bindings);
            for a in arms {
                for p in &mut a.patterns {
                    rewrite_pattern_bindings(p, bindings);
                }
                if let Some(g) = &mut a.guard {
                    rewrite_expr_bindings(g, bindings);
                }
                rewrite_expr_bindings(&mut a.body, bindings);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            rewrite_block_bindings(b, bindings)
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Package Manager: Deterministic `tenon.lock` Generation, Verification & Tree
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
            if p != root && p.join("tenon.toml").is_file() {
                continue;
            }
            collect_pkg_files(root, &p, out)?;
        } else if p.is_file() {
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname == "tenon.toml" || fname.ends_with(".tn") {
                out.push(p);
            }
        }
    }
    Ok(())
}

fn resolve_locked_graph(
    dir: &Path,
    visited: &mut BTreeMap<String, LockedPackage>,
) -> Result<(), String> {
    let manifest = TenonManifest::load_from_dir(dir)?
        .ok_or_else(|| format!("no `tenon.toml` found in `{}`", dir.display()))?;
    let pkg_name = if manifest.name.is_empty() {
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
            source: format!("path:{}", dir.display()),
            sha256: digest,
            deps: dep_names,
        },
    );
    for (dep_name, spec) in &manifest.dependencies {
        if !spec.path.is_empty() {
            let dep_dir = dir.join(&spec.path);
            let canon = fs::canonicalize(&dep_dir).unwrap_or(dep_dir);
            if canon.join("tenon.toml").is_file() {
                resolve_locked_graph(&canon, visited)?;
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
            let synced_dir = resolve_dep_dir(dir, dep_name, spec);
            let sha = if let Some(d) = synced_dir.as_ref().filter(|p| p.is_dir()) {
                hash_package_dir(d)?
            } else {
                let mut h = Sha256::new();
                h.update(git_url.as_bytes());
                if let Some(r) = &spec.rev {
                    h.update(b"@");
                    h.update(r.as_bytes());
                }
                format!("{:x}", h.finalize())
            };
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
        } else if let Some(ver) = &spec.version {
            let synced_dir = resolve_dep_dir(dir, dep_name, spec);
            let sha = if let Some(d) = synced_dir.as_ref().filter(|p| p.is_dir()) {
                hash_package_dir(d)?
            } else {
                "unsynced".into()
            };
            let reg_label = spec
                .registry
                .as_deref()
                .unwrap_or("default");
            visited.entry(dep_name.clone()).or_insert(LockedPackage {
                name: dep_name.clone(),
                version: ver.clone(),
                source: format!("registry:{}#{}", reg_label, ver),
                sha256: sha,
                deps: vec![],
            });
        }
    }
    Ok(())
}

/// Generates a deterministic `tenon.lock` TOML string for the package at `pkg_dir`.
pub fn generate_lockfile(pkg_dir: &Path) -> Result<(String, usize), String> {
    let canon = fs::canonicalize(pkg_dir).unwrap_or_else(|_| pkg_dir.to_path_buf());
    let mut graph = BTreeMap::new();
    resolve_locked_graph(&canon, &mut graph)?;
    let mut out = String::from("# Generated by `tenon pkg lock` — do not edit manually\nversion = 1\n\n");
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

/// Verifies that the current package tree matches `tenon.lock` SHA-256 digests (Fail-Closed).
pub fn verify_lockfile(pkg_dir: &Path) -> Result<usize, String> {
    let lock_path = pkg_dir.join("tenon.lock");
    let existing = fs::read_to_string(&lock_path)
        .map_err(|_| format!("`{}` not found; run `tenon pkg lock` first", lock_path.display()))?;
    let (fresh, count) = generate_lockfile(pkg_dir)?;
    if existing.trim() != fresh.trim() {
        return Err(format!(
            "FAIL-CLOSED: `tenon.lock` drift detected in `{}` (re-run `tenon pkg lock` after auditing changes)",
            pkg_dir.display()
        ));
    }
    Ok(count)
}

/// Formats a human-readable dependency tree for `tenon pkg tree`.
pub fn format_dep_tree(pkg_dir: &Path) -> Result<String, String> {
    let canon = fs::canonicalize(pkg_dir).unwrap_or_else(|_| pkg_dir.to_path_buf());
    let mut graph = BTreeMap::new();
    resolve_locked_graph(&canon, &mut graph)?;
    let manifest = TenonManifest::load_from_dir(&canon)?
        .ok_or_else(|| format!("no `tenon.toml` found in `{}`", canon.display()))?;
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

/// Returns the Tenon package cache root (`TENON_CACHE_DIR` or `$HOME/.tenon/cache`).
pub fn tenon_cache_root() -> PathBuf {
    if let Ok(d) = std::env::var("TENON_CACHE_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    home.join(".tenon").join("cache")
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
    let local_vendor = root_dir.join(".tenon").join("deps").join(dep_name);
    if local_vendor.is_dir() {
        return Some(local_vendor);
    }
    if spec.git.is_some() {
        let rev_slug = sanitize_slug(spec.rev.as_deref().unwrap_or("HEAD"));
        return Some(
            tenon_cache_root()
                .join("git")
                .join(format!("{}-{}", dep_name, rev_slug)),
        );
    }
    if let Some(ver) = &spec.version {
        let ver_slug = sanitize_slug(ver);
        let exact = tenon_cache_root()
            .join("registry")
            .join(format!("{}-{}", dep_name, ver_slug));
        if exact.is_dir() {
            return Some(exact);
        }
        // Fallback: check any synced semver-matching version in cache
        let reg_cache = tenon_cache_root().join("registry");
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
            matches.sort_by(|a, b| a.0.cmp(&b.0));
            if let Some((_, best)) = matches.pop() {
                return Some(best);
            }
        }
        return Some(exact);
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
    if url.starts_with("https://") {
        let mut cmd = std::process::Command::new("curl");
        cmd.args(["-sS", "-X", method, "-w", "\n%{http_code}"]);
        if let Some(ct) = content_type {
            cmd.args(["-H", &format!("Content-Type: {}", ct)]);
        }
        let mut tmp_body: Option<PathBuf> = None;
        if let Some(b) = body {
            let p = std::env::temp_dir().join(format!(
                "tenon_http_body_{}.bin",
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

/// Packs a Tenon package directory into a canonical JSON bundle `{name, version, digest, files}`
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
        let content = fs::read_to_string(&f)
            .map_err(|e| format!("failed to read `{}`: {}", f.display(), e))?;
        file_map.insert(rel, serde_json::Value::String(content));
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

/// Unpacks a Tenon package JSON bundle safely into `dest` and verifies SHA-256 integrity (Fail-Closed).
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
        let Some(content) = content_v.as_str() else {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("invalid non-string file payload for `{}`", rel));
        };
        let target = staging.join(rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&target, content).map_err(|e| e.to_string())?;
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

/// Fetches remote `git` AND HTTP/local registry dependencies declared in `tenon.toml`
/// into `$TENON_CACHE_DIR` / `~/.tenon/cache/{git,registry}/` with SHA-256 verification.
pub fn sync_all_dependencies(
    pkg_dir: &Path,
    default_registry: Option<&str>,
) -> Result<Vec<(String, PathBuf)>, String> {
    let canon = fs::canonicalize(pkg_dir).unwrap_or_else(|_| pkg_dir.to_path_buf());
    let manifest = TenonManifest::load_from_dir(&canon)?
        .ok_or_else(|| format!("no `tenon.toml` found in `{}`", canon.display()))?;
    let cache_root = tenon_cache_root();
    let git_cache_root = cache_root.join("git");
    let reg_cache_root = cache_root.join("registry");
    let mut synced = Vec::new();

    for (dep_name, spec) in &manifest.dependencies {
        if !spec.path.is_empty() {
            continue;
        }
        if let Some(git_url) = &spec.git {
            fs::create_dir_all(&git_cache_root)
                .map_err(|e| format!("failed to create cache dir `{}`: {}", git_cache_root.display(), e))?;
            let rev_slug = sanitize_slug(spec.rev.as_deref().unwrap_or("HEAD"));
            let dest = git_cache_root.join(format!("{}-{}", dep_name, rev_slug));
            if !dest.exists() {
                let mut clone_cmd = std::process::Command::new("git");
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
                        "git clone `{}` failed: {}",
                        git_url,
                        String::from_utf8_lossy(&st.stderr).trim()
                    ));
                }
                if let Some(rev) = &spec.rev {
                    let co = std::process::Command::new("git")
                        .current_dir(&dest)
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
            }
            synced.push((dep_name.clone(), dest));
        } else if let Some(ver_req) = &spec.version {
            fs::create_dir_all(&reg_cache_root)
                .map_err(|e| format!("failed to create cache dir `{}`: {}", reg_cache_root.display(), e))?;
            let env_reg = std::env::var("TENON_REGISTRY").ok();
            let home_default = std::env::var("HOME")
                .map(|h| PathBuf::from(h).join(".tenon").join("registry").to_string_lossy().to_string())
                .unwrap_or_else(|_| std::env::temp_dir().join("tenon_registry").to_string_lossy().to_string());
            let reg = spec
                .registry
                .as_deref()
                .or(default_registry)
                .or(env_reg.as_deref())
                .unwrap_or(&home_default);

            if reg.starts_with("http://") || reg.starts_with("https://") {
                let base = reg.trim_end_matches('/');
                let idx_url = format!("{}/index.json", base);
                let (code, idx_body) = http_request("GET", &idx_url, None, None)?;
                if code != 200 {
                    return Err(format!("registry `{}` returned HTTP {} for index.json", base, code));
                }
                let entries: Vec<serde_json::Value> = serde_json::from_slice(&idx_body)
                    .map_err(|e| format!("invalid registry index.json: {}", e))?;
                let matched = entries
                    .into_iter()
                    .filter(|e| {
                        e.get("name").and_then(|v| v.as_str()) == Some(dep_name.as_str())
                            && e.get("version")
                                .and_then(|v| v.as_str())
                                .is_some_and(|v| semver_matches(ver_req, v))
                    })
                    .max_by(|a, b| {
                        let va = a.get("version").and_then(|v| v.as_str()).unwrap_or("");
                        let vb = b.get("version").and_then(|v| v.as_str()).unwrap_or("");
                        va.cmp(vb)
                    })
                    .ok_or_else(|| {
                        format!(
                            "package `{}@{}` not found in HTTP registry `{}`",
                            dep_name, ver_req, base
                        )
                    })?;
                let resolved_ver = matched
                    .get("version")
                    .and_then(|v| v.as_str())
                    .unwrap_or(ver_req)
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
                    let (pcode, pbody) = http_request("GET", &pkg_url, None, None)?;
                    if pcode != 200 {
                        return Err(format!(
                            "registry `{}` returned HTTP {} for `{}@{}`",
                            base, pcode, dep_name, resolved_ver
                        ));
                    }
                    unpack_package_json(&pbody, &dest, expected_digest)?;
                }
                synced.push((dep_name.clone(), dest));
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
                        e.get("name").and_then(|v| v.as_str()) == Some(dep_name.as_str())
                            && e.get("version")
                                .and_then(|v| v.as_str())
                                .is_some_and(|v| semver_matches(ver_req, v))
                    })
                    .max_by(|a, b| {
                        let va = a.get("version").and_then(|v| v.as_str()).unwrap_or("");
                        let vb = b.get("version").and_then(|v| v.as_str()).unwrap_or("");
                        va.cmp(vb)
                    })
                    .ok_or_else(|| {
                        format!(
                            "package `{}@{}` not found in local registry `{}`",
                            dep_name, ver_req, reg_dir.display()
                        )
                    })?;
                let resolved_ver = matched
                    .get("version")
                    .and_then(|v| v.as_str())
                    .unwrap_or(ver_req)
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
                synced.push((dep_name.clone(), dest));
            }
        }
    }
    Ok(synced)
}

/// Fetches remote `git` dependencies declared in `tenon.toml` into `~/.tenon/cache/git/`
/// (compatible wrapper around `sync_all_dependencies`).
pub fn sync_git_dependencies(pkg_dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    sync_all_dependencies(pkg_dir, None)
}
