use super::*;

impl ProjectLoader {
    pub(super) fn alloc_package_id(&mut self) -> u32 {
        let id = self.next_package_id;
        self.next_package_id += 1;
        id
    }

    pub(super) fn load_dir_package(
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

    pub(super) fn load_single_file(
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
    pub(super) fn load_package_files(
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

pub(super) fn extend_direct_items(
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

pub(super) fn resolve_imported_item(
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

pub(super) fn is_valid_std_dir(p: &Path) -> bool {
    p.is_dir() && p.join("core").is_dir()
}

pub(super) fn find_std_root(start: &Path) -> Option<PathBuf> {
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

pub(super) fn resolve_under_base(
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

pub(super) fn dir_has_tn_files(dir: &Path) -> bool {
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

pub(super) fn resolve_dotted_import(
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

