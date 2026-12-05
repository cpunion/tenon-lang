use super::format::{
    attribute_hover, builtin_hover, find_any_impl_method_span, find_attr_at_position,
    find_attr_decl, find_member_span, find_top_level_item_span, format_attr_decl_hover,
    format_attr_decl_sig, format_fn_hover, format_fn_sig, format_iface_method_sig,
    format_item_hover, format_member_hover, impl_matches_receiver_type, infer_receiver_type,
    is_item_pub, item_completion_info, type_head_base,
};
use super::hints::{collect_call_sites_block, guess_var_type_in_source};
use super::protocol::{
    collect_workspace_tn_files, extract_text_doc_pos, find_word_occurrences, line_col_to_offset,
    line_prefix_before_cursor, line_start_offset, make_doc_symbol, path_to_uri, span_file_uri,
    word_at_position,
};
use super::{AnalyzedDoc, LspServer};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use taut_syntax::{AttrDecl, Block, Item, LayoutEngine, Program, Span, parse_with_file_id};

impl LspServer {
    fn semantic_var_type(
        analyzed: Option<&AnalyzedDoc>,
        text: &str,
        line: usize,
        ch: usize,
        name: &str,
    ) -> Option<String> {
        let an = analyzed?;
        let rep = an.report.as_ref()?;
        let cursor_off = line_col_to_offset(text, line, ch);
        let lookup_at = |off: usize| {
            rep.semantic
                .lookup_var_type(an.active_file_id, off, name)
                .or_else(|| {
                    if an.active_file_id != 0 {
                        rep.semantic.lookup_var_type(0, off, name)
                    } else {
                        None
                    }
                })
        };
        if let Some(ty) = lookup_at(cursor_off) {
            return Some(ty.to_string());
        }
        if an.parse_error.is_some() {
            let lstart = line_start_offset(text, line);
            if let Some(ty) = lookup_at(lstart) {
                return Some(ty.to_string());
            }
        }
        None
    }

    fn semantic_receiver_type_before_dot(
        analyzed: Option<&AnalyzedDoc>,
        text: &str,
        dot_byte_off: usize,
    ) -> Option<String> {
        let an = analyzed?;
        let rep = an.report.as_ref()?;
        let clamped = dot_byte_off.min(text.len());
        let trimmed_end = text[..clamped].trim_end().len();
        if trimmed_end == 0 {
            return None;
        }
        rep.semantic
            .lookup_expr_type_ending_at(an.active_file_id, trimmed_end)
            .or_else(|| {
                if an.active_file_id != 0 {
                    rep.semantic.lookup_expr_type_ending_at(0, trimmed_end)
                } else {
                    None
                }
            })
            .map(|s| s.to_string())
    }

    fn semantic_binding_def<'a>(
        analyzed: Option<&'a AnalyzedDoc>,
        text: &str,
        line: usize,
        ch: usize,
        name: &str,
    ) -> Option<&'a taut_verify::ScopedBindingDef> {
        let an = analyzed?;
        let rep = an.report.as_ref()?;
        let cursor_off = line_col_to_offset(text, line, ch);
        rep.semantic
            .lookup_binding_def(an.active_file_id, cursor_off, name)
            .or_else(|| {
                if an.active_file_id != 0 {
                    rep.semantic.lookup_binding_def(0, cursor_off, name)
                } else {
                    None
                }
            })
    }

    fn scoped_local_occurrences(
        analyzed: Option<&AnalyzedDoc>,
        text: &str,
        line: usize,
        ch: usize,
        word: &str,
    ) -> Option<Vec<(u32, u32, u32)>> {
        let an = analyzed?;
        let rep = an.report.as_ref()?;
        let def = Self::semantic_binding_def(Some(an), text, line, ch, word)?;
        let mut out = Vec::new();
        for (l, sc, ec) in find_word_occurrences(text, word) {
            let off = line_col_to_offset(text, l as usize, sc as usize);
            if off < def.scope_start || off > def.scope_end {
                continue;
            }
            if off > 0 && text.as_bytes()[off - 1] == b'.' {
                continue;
            }
            let occ_def = rep
                .semantic
                .lookup_binding_def(an.active_file_id, off, word)
                .or_else(|| {
                    if an.active_file_id != 0 {
                        rep.semantic.lookup_binding_def(0, off, word)
                    } else {
                        None
                    }
                });
            if let Some(od) = occ_def {
                if od.scope_start == def.scope_start
                    && od.scope_end == def.scope_end
                    && od.def_span.start == def.def_span.start
                {
                    out.push((l, sc, ec));
                }
            }
        }
        if out.is_empty() { None } else { Some(out) }
    }

    pub(super) fn handle_hover(&self, params: &Value) -> Value {
        let Some((uri, line, ch)) = extract_text_doc_pos(params) else {
            return Value::Null;
        };
        let Some(doc) = self.docs.get(&uri) else {
            return Value::Null;
        };
        let Some(tok) = word_at_position(&doc.text, line, ch) else {
            return Value::Null;
        };
        if tok.is_string_lit {
            return Value::Null;
        }
        let analyzed = self.analysis.get(&uri);
        let prog = analyzed.and_then(|a| a.full_program.as_ref().or(a.raw_program.as_ref()));
        let report = analyzed.and_then(|a| a.report.as_ref());

        if tok.is_attr {
            let active_fid = analyzed.map(|a| a.active_file_id).unwrap_or(0);
            if let Some(prog) = prog {
                let exact_name = find_attr_at_position(prog, active_fid, line, ch)
                    .map(|a| a.name.as_str())
                    .unwrap_or(&tok.word);
                if let Some(ad) = find_attr_decl(prog, exact_name) {
                    let md = format_attr_decl_hover(ad);
                    return json!({ "contents": { "kind": "markdown", "value": md } });
                }
                if let Some(md) = attribute_hover(exact_name) {
                    return json!({ "contents": { "kind": "markdown", "value": md } });
                }
            }
            if let Some(md) = attribute_hover(&tok.word) {
                return json!({
                    "contents": {
                        "kind": "markdown",
                        "value": md
                    }
                });
            }
            return json!({
                "contents": {
                    "kind": "markdown",
                    "value": format!("```taut\n@{}\n```\n\nCompile-time metadata attribute.", tok.word)
                }
            });
        }

        if let Some(prog) = prog {
            let layout = LayoutEngine::from_program(prog);
            if tok.dot_offset.is_some() || tok.qual_prefix.is_some() {
                // 1. Qualified package symbol (`math.add` -> `math__add`)
                if let Some(pref) = &tok.qual_prefix {
                    let mangled = format!("{}__{}", pref, tok.word);
                    if let Some(md) = format_item_hover(prog, &layout, report, &mangled) {
                        return json!({ "contents": { "kind": "markdown", "value": md } });
                    }
                }
                // 2. Receiver type member (`ctx.json_raw`, `b.doubled`, `wrap(21).describe`, `HttpResponse.text`)
                let recv_ty = tok
                    .dot_offset
                    .and_then(|doff| Self::semantic_receiver_type_before_dot(analyzed, &doc.text, doff))
                    .or_else(|| {
                        tok.qual_prefix.as_deref().and_then(|pref| {
                            Self::semantic_var_type(analyzed, &doc.text, line, ch, pref)
                                .or_else(|| infer_receiver_type(&doc.text, pref, prog))
                        })
                    });
                if let Some(rty) = &recv_ty {
                    if let Some(md) = format_member_hover(prog, rty, &tok.word, report) {
                        return json!({ "contents": { "kind": "markdown", "value": md } });
                    }
                }
                // 3. Fallback: package symbol without prefix mangling, or any impl method matching name
                if let Some(md) = format_item_hover(prog, &layout, report, &tok.word) {
                    return json!({ "contents": { "kind": "markdown", "value": md } });
                }
                for item in &prog.items {
                    if let Item::Impl(im) = item {
                        let target_name = im.target_ty.display_name();
                        for m in &im.methods {
                            if m.name == tok.word {
                                let md = format_fn_hover(m, Some(&target_name), report);
                                return json!({ "contents": { "kind": "markdown", "value": md } });
                            }
                        }
                    }
                }
            } else {
                // Unqualified symbol: only match top-level items (never unrelated impl methods)
                if let Some(md) = format_item_hover(prog, &layout, report, &tok.word) {
                    return json!({ "contents": { "kind": "markdown", "value": md } });
                }
            }
        }

        // Subtype-dependent `refine_cast[T](x)` hover with statically resolved return type
        if tok.qual_prefix.is_none() && tok.word == "refine_cast" {
            if let Some(rep) = report {
                let line_start: usize = doc
                    .text
                    .split_inclusive('\n')
                    .take(line as usize)
                    .map(|s| s.len())
                    .sum();
                let line_end = line_start
                    + doc.text[line_start..]
                        .split('\n')
                        .next()
                        .map(|s| s.len())
                        .unwrap_or(0);
                let cursor_off = line_start + ch as usize;
                if let Some((_, resolved_ty)) = rep
                    .refine_cast_types
                    .iter()
                    .filter(|(off, _)| **off >= line_start && **off <= line_end)
                    .min_by_key(|(off, _)| (**off as isize - cursor_off as isize).abs())
                {
                    let md = format!(
                        "```taut\nrefine_cast -> {}\n```\n\nSubtype-dependent refinement cast statically resolved by `taut-verify` (L0 + Z3 SMT).",
                        resolved_ty
                    );
                    return json!({ "contents": { "kind": "markdown", "value": md } });
                }
            }
        }

        // Compiler-resolved local binding / parameter hover via SemanticIndex
        if tok.qual_prefix.is_none() && tok.dot_offset.is_none() {
            if let Some(vty) = Self::semantic_var_type(analyzed, &doc.text, line, ch, &tok.word) {
                return json!({
                    "contents": {
                        "kind": "markdown",
                        "value": format!("```taut\n{}: {}\n```\n\nLocal binding / parameter.", tok.word, vty)
                    }
                });
            }
        }

        // Builtin / primitive hover fallback
        if tok.qual_prefix.is_none() {
            if let Some(md) = builtin_hover(&tok.word) {
                return json!({
                    "contents": {
                        "kind": "markdown",
                        "value": md
                    }
                });
            }
        }

        Value::Null
    }

    pub(super) fn handle_definition(&self, params: &Value) -> Value {
        let Some((uri, line, ch)) = extract_text_doc_pos(params) else {
            return Value::Null;
        };
        let Some(doc) = self.docs.get(&uri) else {
            return Value::Null;
        };
        let Some(tok) = word_at_position(&doc.text, line, ch) else {
            return Value::Null;
        };
        if tok.is_string_lit {
            return Value::Null;
        }
        let Some(analyzed) = self.analysis.get(&uri) else {
            return Value::Null;
        };
        let Some(prog) = analyzed.full_program.as_ref().or(analyzed.raw_program.as_ref()) else {
            return Value::Null;
        };

        // Declared attributes (`pub attr get(path Text)`, `@g.kernel`, `@http.route`) jump straight
        // to their exact defining `pub attr` declaration across files (even when aliased or shadowed)!
        if tok.is_attr {
            let exact_name = find_attr_at_position(prog, analyzed.active_file_id, line, ch)
                .map(|a| a.name.as_str())
                .unwrap_or(&tok.word);
            if let Some(ad) = find_attr_decl(prog, exact_name) {
                let target_uri = span_file_uri(prog, ad.span, &uri);
                let l0 = ad.span.line.saturating_sub(1);
                let c0 = ad.span.col.saturating_sub(1);
                let short_len = ad
                    .canonical()
                    .rsplit('.')
                    .next()
                    .unwrap_or(&ad.name)
                    .len()
                    .max(1);
                return json!({
                    "uri": target_uri,
                    "range": {
                        "start": { "line": l0, "character": c0 },
                        "end": { "line": l0, "character": c0 + short_len }
                    }
                });
            }
            return Value::Null;
        }

        let found_span = if tok.dot_offset.is_some() || tok.qual_prefix.is_some() {
            let recv_ty = tok
                .dot_offset
                .and_then(|doff| Self::semantic_receiver_type_before_dot(Some(analyzed), &doc.text, doff))
                .or_else(|| {
                    tok.qual_prefix.as_deref().and_then(|pref| {
                        Self::semantic_var_type(Some(analyzed), &doc.text, line, ch, pref)
                            .or_else(|| infer_receiver_type(&doc.text, pref, prog))
                    })
                });
            tok.qual_prefix
                .as_deref()
                .and_then(|pref| find_top_level_item_span(prog, &format!("{}__{}", pref, tok.word)))
                .or_else(|| {
                    recv_ty
                        .as_deref()
                        .and_then(|rty| find_member_span(prog, rty, &tok.word))
                })
                .or_else(|| find_any_impl_method_span(prog, &tok.word))
                .or_else(|| find_top_level_item_span(prog, &tok.word))
        } else {
            // Unqualified symbol: prefer enclosing local/parameter binding definition, then top-level items
            Self::semantic_binding_def(Some(analyzed), &doc.text, line, ch, &tok.word)
                .map(|d| d.def_span)
                .or_else(|| find_top_level_item_span(prog, &tok.word))
        };

        if let Some(span) = found_span {
            let target_uri = span_file_uri(prog, span, &uri);
            let l0 = span.line.saturating_sub(1);
            let c0 = span.col.saturating_sub(1);
            return json!({
                "uri": target_uri,
                "range": {
                    "start": { "line": l0, "character": c0 },
                    "end": { "line": l0, "character": c0 + tok.word.len() }
                }
            });
        }

        Value::Null
    }

    pub(super) fn handle_completion(&self, params: &Value) -> Value {
        let Some((uri, line, ch)) = extract_text_doc_pos(params) else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(&uri) else {
            return json!([]);
        };

        let analyzed = self.analysis.get(&uri);
        let prog = analyzed.and_then(|a| a.full_program.as_ref().or(a.raw_program.as_ref()));
        let raw_prog = analyzed.and_then(|a| a.raw_program.as_ref());

        let line_prefix = line_prefix_before_cursor(&doc.text, line, ch);
        let mut items: Vec<Value> = Vec::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();

        // 1. Attribute completion after `@` or `@mod.` (supports aliased & imported domain modules!)
        if let Some((_, raw_tail)) = line_prefix.rsplit_once('@') {
            if raw_tail
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
            {
                let active_fid = analyzed.map(|a| a.active_file_id).unwrap_or(0);
                // Map imported namespace alias -> dotted module path (e.g. `g -> std.nn.gpu`, `http -> demo.acme.http`)
                let mut ns_to_mod: BTreeMap<String, String> = BTreeMap::new();
                let mut direct_mod_paths: Vec<String> = Vec::new();
                if let Some(rp) = raw_prog {
                    for it in &rp.items {
                        if let Item::Import { path, alias, kind, .. } = it {
                            match kind {
                                Some(taut_syntax::ImportKind::Package(segs)) => {
                                    let dotted = segs.join(".");
                                    let ns = alias
                                        .clone()
                                        .unwrap_or_else(|| segs.last().cloned().unwrap_or_default());
                                    if !ns.is_empty() {
                                        ns_to_mod.insert(ns, dotted.clone());
                                    }
                                    if alias.is_none() && segs.len() > 1 {
                                        ns_to_mod.insert(dotted, segs.join("."));
                                    }
                                }
                                Some(taut_syntax::ImportKind::Glob(segs))
                                | Some(taut_syntax::ImportKind::Selective { segments: segs, .. }) => {
                                    direct_mod_paths.push(segs.join("."));
                                }
                                _ => {
                                    let ns = alias.clone().unwrap_or_else(|| {
                                        path.rsplit('.').next().unwrap_or("").to_string()
                                    });
                                    if !ns.is_empty() {
                                        ns_to_mod.insert(ns, path.clone());
                                    }
                                }
                            }
                        }
                    }
                }

                // Helper: determine whether `a` belongs to module path `mod_path`
                let attr_belongs_to_mod = |a: &AttrDecl, mod_path: &str| -> bool {
                    let canon = a.canonical();
                    let mod_prefix = format!("{}.", mod_path);
                    if canon.starts_with(&mod_prefix) {
                        return true;
                    }
                    // Builtin-aliased stdlib domains (`std.nn.gpu` / `std.gpu.attr` -> `gpu.*`, etc.)
                    let domain_tag = match mod_path {
                        "std.nn.gpu" | "std.gpu" | "std.gpu.attr" | "std.gpu.metal.gpu" | "std.gpu.vulkan.gpu" => Some("gpu."),
                        "std.mem" | "std.mem.mem" => Some("mem."),
                        "std.ffi" | "std.ffi.ffi" => Some("ffi."),
                        "std.verify" | "std.verify.verify" => Some("verify."),
                        "std.evolve" | "std.evolve.evolve" => Some("evolve."),
                        "std.lock" | "std.lock.lock" => Some("lock."),
                        "std.sync" | "std.sync.topology" => Some("sync."),
                        "std.web" | "std.web.app" => Some("web."),
                        "std.db" | "std.db.ddl" => Some("db."),
                        _ => None,
                    };
                    if let Some(pref) = domain_tag {
                        if canon.starts_with(pref) {
                            return true;
                        }
                    }
                    // Fallback: match source file path suffix (`acme/http.taut` for `demo.acme.http`)
                    if let Some(sf) = prog.and_then(|p| p.source_files.get(a.span.file_id as usize)) {
                        let norm = sf.replace('\\', "/");
                        let rel_taut = format!("/{}.taut", mod_path.replace('.', "/"));
                        let rel_dir = format!("/{}/", mod_path.replace('.', "/"));
                        if norm.ends_with(&rel_taut) || norm.contains(&rel_dir) {
                            return true;
                        }
                        // Also allow package-root relative path (strip first pkg segment, e.g. `demo.acme.http` -> `/acme/http.taut`)
                        if let Some((_, rest)) = mod_path.split_once('.') {
                            let sub_taut = format!("/{}.taut", rest.replace('.', "/"));
                            if norm.ends_with(&sub_taut) {
                                return true;
                            }
                        }
                    }
                    false
                };

                // Case 1a: Module-qualified completion after `@ns.` (e.g. `@g.`, `@http.`, `@lock.`)
                if let Some((ns_part, _member_partial)) = raw_tail.rsplit_once('.') {
                    if let (Some(prog), Some(mod_path)) = (prog, ns_to_mod.get(ns_part)) {
                        for it in &prog.items {
                            if let Item::AttrDecl(a) = it {
                                if a.is_pub && attr_belongs_to_mod(a, mod_path) {
                                    let short = a
                                        .canonical()
                                        .rsplit('.')
                                        .next()
                                        .unwrap_or(&a.name)
                                        .to_string();
                                    if seen.insert(short.clone()) {
                                        items.push(json!({
                                            "label": short,
                                            "kind": 14,
                                            "detail": format_attr_decl_sig(a),
                                            "documentation": {
                                                "kind": "markdown",
                                                "value": format_attr_decl_hover(a)
                                            }
                                        }));
                                    }
                                }
                            }
                        }
                    }
                    if ns_part == "comptime" && seen.insert("check".to_string()) {
                        items.push(json!({
                            "label": "check",
                            "kind": 14,
                            "detail": "@comptime.check — Compile-time static verifier hook"
                        }));
                    }
                    return json!(items);
                }

                // Case 1b: Bare `@` or `@prefix` completion: local attrs, imported `@ns.member` attrs, and core attrs
                if let Some(prog) = prog {
                    for it in &prog.items {
                        if let Item::AttrDecl(a) = it {
                            let short = a
                                .canonical()
                                .rsplit('.')
                                .next()
                                .unwrap_or(&a.name)
                                .to_string();
                            // Locally defined in this file -> bare `@short`
                            if a.span.file_id == active_fid {
                                if seen.insert(short.clone()) {
                                    items.push(json!({
                                        "label": short,
                                        "kind": 14,
                                        "detail": format_attr_decl_sig(a)
                                    }));
                                }
                            }
                            // Imported via `import mod as ns` -> `@ns.short`
                            if a.is_pub {
                                for (ns, mod_path) in &ns_to_mod {
                                    if !ns.contains('.') && attr_belongs_to_mod(a, mod_path) {
                                        let label = format!("{}.{}", ns, short);
                                        if seen.insert(label.clone()) {
                                            items.push(json!({
                                                "label": label,
                                                "kind": 14,
                                                "detail": format_attr_decl_sig(a)
                                            }));
                                        }
                                    }
                                }
                                for mp in &direct_mod_paths {
                                    if attr_belongs_to_mod(a, mp) && seen.insert(short.clone()) {
                                        items.push(json!({
                                            "label": short.clone(),
                                            "kind": 14,
                                            "detail": format_attr_decl_sig(a)
                                        }));
                                    }
                                }
                            }
                        }
                    }
                }
                // Always suggest core unprefixed language attributes (no import required)
                for (attr, detail) in [
                    ("test", "Unit test function discovered by `taut test`"),
                    ("ghost", "Proof-only field or function erased before codegen"),
                    ("bitfield(UInt16)", "Bit-packed record backed by unsigned integer (`@bits(N)` on fields)"),
                    ("bits(1)", "Bit-width of a field inside a `@bitfield(...)` record"),
                    ("must_use", "Require callers to consume or explicitly `discard` return value"),
                    ("linear", "Must-consume linear resource handle (compile-time leak/use-after-free check)"),
                    ("derive(Eq, Hash, ToJson, FromJson)", "Compile-time interface derivation"),
                    ("derive_impl(Trait)", "Register a pure-Taut compile-time trait derive generator"),
                    ("comptime.check", "Register a pure-Taut compile-time static verification hook"),
                    ("cfg(os = \"macos\")", "Conditional compilation attribute"),
                    ("inline(always)", "Inline optimization hint"),
                    ("cold", "Cold-path optimization hint"),
                    ("redact", "Mark field as redacted for logging/debug derives"),
                ] {
                    let key = attr.split('(').next().unwrap_or(attr);
                    if seen.insert(key.to_string()) {
                        items.push(json!({
                            "label": attr,
                            "kind": 14,
                            "detail": detail
                        }));
                    }
                }
                return json!(items);
            }
        }

        // 2. Member / package completion after `.` (supports both `ident.` and chained `expr.`)
        if let Some(dot_idx) = line_prefix.rfind('.') {
            let after_dot = &line_prefix[dot_idx + 1..];
            if after_dot.chars().all(|c| c.is_alphanumeric() || c == '_') {
                let before_dot = &line_prefix[..dot_idx];
                let receiver_ident: String = before_dot
                    .chars()
                    .rev()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                let dot_byte_off = line_start_offset(&doc.text, line) + dot_idx;
                let expr_recv_ty =
                    Self::semantic_receiver_type_before_dot(analyzed, &doc.text, dot_byte_off);

                if expr_recv_ty.is_some() || !receiver_ident.is_empty() {
                    if let Some(prog) = prog {
                        if !receiver_ident.is_empty() {
                            // 2a. Check if `receiver_ident` is a package namespace alias from raw imports
                            let mut pkg_aliases = BTreeSet::new();
                            if let Some(rp) = raw_prog {
                                for it in &rp.items {
                                    if let Item::Import { path, alias, kind, .. } = it {
                                        let ns = alias.clone().unwrap_or_else(|| {
                                            if let Some(taut_syntax::ImportKind::Package(segs)) = kind {
                                                segs.last().cloned().unwrap_or_default()
                                            } else {
                                                path.rsplit('.').next().unwrap_or("").to_string()
                                            }
                                        });
                                        if !ns.is_empty() {
                                            pkg_aliases.insert(ns);
                                        }
                                    }
                                }
                            }

                            if pkg_aliases.contains(&receiver_ident) {
                                let prefix_mangled = format!("{}__", receiver_ident);
                                for it in &prog.items {
                                    if let Some((name, kind_num, detail)) = item_completion_info(it) {
                                        if let Some(short) = name.strip_prefix(&prefix_mangled) {
                                            if seen.insert(short.to_string()) {
                                                items.push(json!({
                                                    "label": short,
                                                    "kind": kind_num,
                                                    "detail": detail
                                                }));
                                            }
                                        } else if is_item_pub(it) && seen.insert(name.clone()) {
                                            items.push(json!({
                                                "label": name,
                                                "kind": kind_num,
                                                "detail": detail
                                            }));
                                        }
                                    }
                                }
                            }

                            // 2b. Check if `receiver_ident` is a type name (enum variants / assoc methods)
                            for it in &prog.items {
                                match it {
                                    Item::Enum(e) if e.name == receiver_ident => {
                                        for v in &e.variants {
                                            if seen.insert(v.name.clone()) {
                                                items.push(json!({
                                                    "label": v.name,
                                                    "kind": 20,
                                                    "detail": format!("enum variant of {}", e.name)
                                                }));
                                            }
                                        }
                                    }
                                    Item::Impl(im) if im.target_ty.display_name() == receiver_ident => {
                                        for m in &im.methods {
                                            if seen.insert(m.name.clone()) {
                                                items.push(json!({
                                                    "label": m.name,
                                                    "kind": 2,
                                                    "detail": format_fn_sig(m)
                                                }));
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }

                        // 2c. Resolve chained expression or local variable/parameter receiver type
                        // authoritatively via SemanticIndex, falling back to text heuristics only if unavailable.
                        let resolved_recv_ty = expr_recv_ty.or_else(|| {
                            if receiver_ident.is_empty() {
                                None
                            } else {
                                Self::semantic_var_type(analyzed, &doc.text, line, ch, &receiver_ident)
                                    .or_else(|| infer_receiver_type(&doc.text, &receiver_ident, prog))
                                    .or_else(|| guess_var_type_in_source(&doc.text, &receiver_ident))
                            }
                        });
                        if let Some(var_ty) = resolved_recv_ty {
                            let var_base = type_head_base(&var_ty);
                            for it in &prog.items {
                                match it {
                                    Item::Record(r) if r.name == var_base => {
                                        for f in &r.fields {
                                            if seen.insert(f.name.clone()) {
                                                items.push(json!({
                                                    "label": f.name,
                                                    "kind": 5,
                                                    "detail": f.ty.display_name()
                                                }));
                                            }
                                        }
                                    }
                                    Item::Bitfield(b) if b.name == var_base => {
                                        for f in &b.fields {
                                            if seen.insert(f.name.clone()) {
                                                items.push(json!({
                                                    "label": f.name,
                                                    "kind": 5,
                                                    "detail": format!("{} bit(s)", f.bits)
                                                }));
                                            }
                                        }
                                        if seen.insert("raw".into()) {
                                            items.push(json!({
                                                "label": "raw",
                                                "kind": 2,
                                                "detail": format!("fn raw(self) {}", b.backing_ty.display_name())
                                            }));
                                        }
                                    }
                                    Item::Union(u) if u.name == var_base => {
                                        for f in &u.fields {
                                            if seen.insert(f.name.clone()) {
                                                items.push(json!({
                                                    "label": f.name,
                                                    "kind": 5,
                                                    "detail": f.ty.display_name()
                                                }));
                                            }
                                        }
                                    }
                                    Item::Impl(im) if impl_matches_receiver_type(im, &var_ty) => {
                                        for m in &im.methods {
                                            if seen.insert(m.name.clone()) {
                                                items.push(json!({
                                                    "label": m.name,
                                                    "kind": 2,
                                                    "detail": format_fn_sig(m)
                                                }));
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    return json!(items);
                }
            }
        }

        // 3. General identifier completion: in-scope items + keywords + primitive/SIMD types
        if let Some(prog) = prog {
            for it in &prog.items {
                if let Some((name, kind_num, detail)) = item_completion_info(it) {
                    if !name.starts_with("__") && seen.insert(name.clone()) {
                        items.push(json!({
                            "label": name,
                            "kind": kind_num,
                            "detail": detail
                        }));
                    }
                }
            }
        }

        for kw in [
            "fn", "pure", "comptime", "macro", "quote", "record", "enum", "interface", "impl",
            "type", "const", "union", "bitfield", "import", "as", "pub", "unsafe", "defer", "test",
            "where", "requires", "ensures", "invariant", "decreases", "match", "if", "else",
            "while", "for", "in", "break", "continue", "return", "let", "var", "assert", "mutate",
            "inout", "dyn", "async", "await", "extern", "true", "false",
        ] {
            if seen.insert(kw.into()) {
                items.push(json!({ "label": kw, "kind": 14, "detail": "keyword" }));
            }
        }

        for ty in [
            "Int", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64",
            "ISize", "USize", "Float", "Float16", "BFloat16", "Float32", "Float64", "Bool", "Text", "Bytes", "BytesSlice",
            "List", "Map", "Option", "Result", "Store", "Channel", "Mutex", "AtomicInt", "Ptr",
            "MutPtr", "Float16x8", "Float32x4", "Float32x8", "Float64x4", "Int32x4", "Int64x4", "UInt8x16",
            "Tensor", "Matrix", "Tensor3D", "Tensor4D", "Shape",
        ] {
            if seen.insert(ty.into()) {
                items.push(json!({ "label": ty, "kind": 22, "detail": "built-in type" }));
            }
        }

        json!(items)
    }

    pub(super) fn handle_document_symbol(&self, params: &Value) -> Value {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(|u| u.as_str())
        else {
            return json!([]);
        };
        let Some(analyzed) = self.analysis.get(uri) else {
            return json!([]);
        };
        let Some(prog) = analyzed.raw_program.as_ref().or(analyzed.full_program.as_ref()) else {
            return json!([]);
        };

        let mut syms = Vec::new();
        for item in &prog.items {
            match item {
                Item::Fn(f) => {
                    syms.push(make_doc_symbol(&f.name, 12, f.span, format_fn_sig(f), vec![]));
                }
                Item::ExternFn(ef) => {
                    syms.push(make_doc_symbol(
                        &ef.name,
                        12,
                        ef.span,
                        format!("extern \"C\" fn {}", ef.name),
                        vec![],
                    ));
                }
                Item::Record(r) => {
                    let children: Vec<Value> = r
                        .fields
                        .iter()
                        .map(|f| make_doc_symbol(&f.name, 8, f.span, f.ty.display_name(), vec![]))
                        .collect();
                    syms.push(make_doc_symbol(&r.name, 23, r.span, "record".into(), children));
                }
                Item::Union(u) => {
                    let children: Vec<Value> = u
                        .fields
                        .iter()
                        .map(|f| make_doc_symbol(&f.name, 8, f.span, f.ty.display_name(), vec![]))
                        .collect();
                    syms.push(make_doc_symbol(&u.name, 23, u.span, "union".into(), children));
                }
                Item::Bitfield(b) => {
                    let children: Vec<Value> = b
                        .fields
                        .iter()
                        .map(|f| {
                            make_doc_symbol(&f.name, 8, f.span, format!("{} bits", f.bits), vec![])
                        })
                        .collect();
                    syms.push(make_doc_symbol(
                        &b.name,
                        23,
                        b.span,
                        format!("bitfield({})", b.backing_ty.display_name()),
                        children,
                    ));
                }
                Item::Enum(e) => {
                    let children: Vec<Value> = e
                        .variants
                        .iter()
                        .map(|v| make_doc_symbol(&v.name, 22, v.span, "variant".into(), vec![]))
                        .collect();
                    syms.push(make_doc_symbol(&e.name, 10, e.span, "enum".into(), children));
                }
                Item::Interface(i) => {
                    let children: Vec<Value> = i
                        .methods
                        .iter()
                        .map(|m| make_doc_symbol(&m.name, 6, m.span, format_iface_method_sig(m), vec![]))
                        .collect();
                    syms.push(make_doc_symbol(&i.name, 11, i.span, "interface".into(), children));
                }
                Item::Impl(im) => {
                    let label = if let Some(iface) = &im.interface {
                        format!("impl {} for {}", iface.display_name(), im.target_ty.display_name())
                    } else {
                        format!("impl {}", im.target_ty.display_name())
                    };
                    let children: Vec<Value> = im
                        .methods
                        .iter()
                        .map(|m| make_doc_symbol(&m.name, 6, m.span, format_fn_sig(m), vec![]))
                        .collect();
                    syms.push(make_doc_symbol(&label, 5, im.span, "impl".into(), children));
                }
                Item::TypeAlias(ta) => {
                    syms.push(make_doc_symbol(
                        &ta.name,
                        26,
                        ta.span,
                        format!("type = {}", ta.base.display_name()),
                        vec![],
                    ));
                }
                Item::Const(c) => {
                    syms.push(make_doc_symbol(
                        &c.name,
                        14,
                        c.span,
                        c.ty.display_name(),
                        vec![],
                    ));
                }
                Item::Macro(m) => {
                    syms.push(make_doc_symbol(&m.name, 12, m.span, "macro".into(), vec![]));
                }
                Item::AttrDecl(a) => {
                    syms.push(make_doc_symbol(
                        &format!("@{}", a.name),
                        14,
                        a.span,
                        format_attr_decl_sig(a),
                        vec![],
                    ));
                }
                _ => {}
            }
        }
        json!(syms)
    }


    pub(super) fn handle_document_highlight(&self, params: &Value) -> Value {
        let Some(uri) = params.pointer("/textDocument/uri").and_then(|v| v.as_str()) else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let line = params.pointer("/position/line").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let col = params.pointer("/position/character").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let Some(tok) = word_at_position(&doc.text, line, col) else {
            return json!([]);
        };
        let word = tok.word;
        let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let mut out = Vec::new();
        for (ln_idx, ln_str) in doc.text.lines().enumerate() {
            let bytes = ln_str.as_bytes();
            let wbytes = word.as_bytes();
            if wbytes.is_empty() || bytes.len() < wbytes.len() {
                continue;
            }
            let mut i = 0;
            while i + wbytes.len() <= bytes.len() {
                if &bytes[i..i + wbytes.len()] == wbytes {
                    let prev_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
                    let next_ok = i + wbytes.len() == bytes.len()
                        || !is_ident_byte(bytes[i + wbytes.len()]);
                    if prev_ok && next_ok {
                        out.push(json!({
                            "range": {
                                "start": { "line": ln_idx, "character": i },
                                "end": { "line": ln_idx, "character": i + wbytes.len() }
                            },
                            "kind": 1
                        }));
                        i += wbytes.len();
                        continue;
                    }
                }
                i += 1;
            }
        }
        json!(out)
    }

    pub(super) fn handle_folding_range(&self, params: &Value) -> Value {
        let Some(uri) = params.pointer("/textDocument/uri").and_then(|v| v.as_str()) else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let mut ranges = Vec::new();
        let mut brace_stack: Vec<usize> = Vec::new();
        let mut in_str = false;
        let mut escaped = false;
        for (ln_idx, line) in doc.text.lines().enumerate() {
            let bytes = line.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let b = bytes[i];
                if in_str {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                    i += 1;
                    continue;
                }
                if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    break;
                }
                if b == b'"' {
                    in_str = true;
                } else if b == b'{' {
                    brace_stack.push(ln_idx);
                } else if b == b'}' {
                    if let Some(start_ln) = brace_stack.pop() {
                        if ln_idx > start_ln {
                            ranges.push(json!({
                                "startLine": start_ln,
                                "endLine": ln_idx,
                                "kind": "region"
                            }));
                        }
                    }
                }
                i += 1;
            }
        }
        ranges.sort_by_key(|r| r["startLine"].as_u64().unwrap_or(0));
        json!(ranges)
    }


    pub(super) fn handle_references(&self, params: &Value) -> Value {
        let Some((uri, line, ch)) = extract_text_doc_pos(params) else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(&uri) else {
            return json!([]);
        };
        let Some(tok) = word_at_position(&doc.text, line, ch) else {
            return json!([]);
        };
        if tok.dot_offset.is_none() && tok.qual_prefix.is_none() {
            if let Some(scoped) = Self::scoped_local_occurrences(
                self.analysis.get(&uri),
                &doc.text,
                line,
                ch,
                &tok.word,
            ) {
                let locs: Vec<Value> = scoped
                    .into_iter()
                    .map(|(l, start_col, end_col)| {
                        json!({
                            "uri": uri,
                            "range": {
                                "start": { "line": l, "character": start_col },
                                "end": { "line": l, "character": end_col }
                            }
                        })
                    })
                    .collect();
                return json!(locs);
            }
        }
        let mut locs: Vec<Value> = Vec::new();
        for (doc_uri, text) in self.workspace_documents() {
            for (l, start_col, end_col) in find_word_occurrences(&text, &tok.word) {
                locs.push(json!({
                    "uri": doc_uri,
                    "range": {
                        "start": { "line": l, "character": start_col },
                        "end": { "line": l, "character": end_col }
                    }
                }));
            }
        }
        json!(locs)
    }

    pub(super) fn handle_rename(&self, params: &Value) -> Value {
        let Some((uri, line, ch)) = extract_text_doc_pos(params) else {
            return Value::Null;
        };
        let Some(new_name) = params.get("newName").and_then(|v| v.as_str()) else {
            return Value::Null;
        };
        let Some(doc) = self.docs.get(&uri) else {
            return Value::Null;
        };
        let Some(tok) = word_at_position(&doc.text, line, ch) else {
            return Value::Null;
        };
        if tok.dot_offset.is_none() && tok.qual_prefix.is_none() {
            if let Some(scoped) = Self::scoped_local_occurrences(
                self.analysis.get(&uri),
                &doc.text,
                line,
                ch,
                &tok.word,
            ) {
                let edits: Vec<Value> = scoped
                    .into_iter()
                    .map(|(l, start_col, end_col)| {
                        json!({
                            "range": {
                                "start": { "line": l, "character": start_col },
                                "end": { "line": l, "character": end_col }
                            },
                            "newText": new_name
                        })
                    })
                    .collect();
                let mut changes = serde_json::Map::new();
                changes.insert(uri, Value::Array(edits));
                return json!({ "changes": Value::Object(changes) });
            }
        }
        let mut changes = serde_json::Map::new();
        for (doc_uri, text) in self.workspace_documents() {
            let edits: Vec<Value> = find_word_occurrences(&text, &tok.word)
                .into_iter()
                .map(|(l, start_col, end_col)| {
                    json!({
                        "range": {
                            "start": { "line": l, "character": start_col },
                            "end": { "line": l, "character": end_col }
                        },
                        "newText": new_name
                    })
                })
                .collect();
            if !edits.is_empty() {
                changes.insert(doc_uri, Value::Array(edits));
            }
        }
        json!({ "changes": Value::Object(changes) })
    }

    pub(super) fn handle_implementation(&self, params: &Value) -> Value {
        let Some((uri, line, ch)) = extract_text_doc_pos(params) else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(&uri) else {
            return json!([]);
        };
        let Some(tok) = word_at_position(&doc.text, line, ch) else {
            return json!([]);
        };
        let target = &tok.word;
        let mut locs: Vec<Value> = Vec::new();
        for (doc_uri, text) in self.workspace_documents() {
            let Ok(prog) = parse_with_file_id(&text, 0) else {
                continue;
            };
            for item in &prog.items {
                if let Item::Impl(imp) = item {
                    let iface_matches = imp.interface.as_ref().is_some_and(|i| {
                        let dn = i.display_name();
                        let base = dn.split('[').next().unwrap_or(&dn);
                        let short = base.rsplit('.').next().unwrap_or(base);
                        short == target || base == target
                    });
                    let target_matches = {
                        let dn = imp.target_ty.display_name();
                        let base = dn.split('[').next().unwrap_or(&dn);
                        let short = base.rsplit('.').next().unwrap_or(base);
                        short == target || base == target
                    };
                    if iface_matches || target_matches {
                        let l0 = imp.span.line.saturating_sub(1);
                        let c0 = imp.span.col.saturating_sub(1);
                        locs.push(json!({
                            "uri": doc_uri,
                            "range": {
                                "start": { "line": l0, "character": c0 },
                                "end": { "line": l0, "character": c0 + 4 }
                            }
                        }));
                    }
                }
            }
        }
        json!(locs)
    }

    pub(super) fn make_call_hierarchy_item(uri: &str, name: &str, span: Span, detail: &str) -> Value {
        let l0 = span.line.saturating_sub(1);
        let c0 = span.col.saturating_sub(1);
        let range = json!({
            "start": { "line": l0, "character": c0 },
            "end": { "line": l0, "character": c0 + name.len() }
        });
        json!({
            "name": name,
            "kind": 12,
            "detail": detail,
            "uri": uri,
            "range": range,
            "selectionRange": range,
            "data": { "name": name, "uri": uri }
        })
    }

    pub(super) fn handle_prepare_call_hierarchy(&self, params: &Value) -> Value {
        let Some((uri, line, ch)) = extract_text_doc_pos(params) else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(&uri) else {
            return json!([]);
        };
        let Some(tok) = word_at_position(&doc.text, line, ch) else {
            return json!([]);
        };
        let target = &tok.word;
        for (doc_uri, text) in self.workspace_documents() {
            let Ok(prog) = parse_with_file_id(&text, 0) else {
                continue;
            };
            for item in &prog.items {
                match item {
                    Item::Fn(f) if f.name == *target => {
                        return json!([Self::make_call_hierarchy_item(&doc_uri, &f.name, f.span, "fn")]);
                    }
                    Item::Impl(imp) => {
                        for m in &imp.methods {
                            if m.name == *target {
                                let detail = format!("impl {}", imp.target_ty.display_name());
                                return json!([Self::make_call_hierarchy_item(&doc_uri, &m.name, m.span, &detail)]);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        json!([])
    }

    pub(super) fn handle_call_hierarchy_incoming(&self, params: &Value) -> Value {
        let Some(target_name) = params
            .get("item")
            .and_then(|it| it.get("name"))
            .and_then(|n| n.as_str())
        else {
            return json!([]);
        };
        let mut incoming = Vec::new();
        for (doc_uri, text) in self.workspace_documents() {
            let Ok(prog) = parse_with_file_id(&text, 0) else {
                continue;
            };
            let check_caller = |caller_name: &str, caller_span: Span, body: &Block, detail: &str, out: &mut Vec<Value>| {
                let mut calls = Vec::new();
                collect_call_sites_block(body, &mut calls);
                let ranges: Vec<Value> = calls
                    .into_iter()
                    .filter(|(cname, _)| cname == target_name)
                    .map(|(_, sp)| {
                        let l0 = sp.line.saturating_sub(1);
                        let c0 = sp.col.saturating_sub(1);
                        json!({
                            "start": { "line": l0, "character": c0 },
                            "end": { "line": l0, "character": c0 + target_name.len() }
                        })
                    })
                    .collect();
                if !ranges.is_empty() {
                    out.push(json!({
                        "from": Self::make_call_hierarchy_item(&doc_uri, caller_name, caller_span, detail),
                        "fromRanges": ranges
                    }));
                }
            };
            for item in &prog.items {
                match item {
                    Item::Fn(f) => check_caller(&f.name, f.span, &f.body, "fn", &mut incoming),
                    Item::Impl(imp) => {
                        let detail = format!("impl {}", imp.target_ty.display_name());
                        for m in &imp.methods {
                            check_caller(&m.name, m.span, &m.body, &detail, &mut incoming);
                        }
                    }
                    _ => {}
                }
            }
        }
        json!(incoming)
    }

    pub(super) fn handle_call_hierarchy_outgoing(&self, params: &Value) -> Value {
        let Some(item) = params.get("item") else {
            return json!([]);
        };
        let Some(src_name) = item.get("name").and_then(|n| n.as_str()) else {
            return json!([]);
        };
        let src_uri = item.get("uri").and_then(|u| u.as_str()).unwrap_or("");
        let docs = self.workspace_documents();
        // Index all known functions/methods across workspace for `to` resolution
        let mut fn_defs: BTreeMap<String, (String, Span, String)> = BTreeMap::new();
        let mut target_body: Option<Block> = None;
        for (doc_uri, text) in &docs {
            let Ok(prog) = parse_with_file_id(text, 0) else {
                continue;
            };
            for it in &prog.items {
                match it {
                    Item::Fn(f) => {
                        fn_defs
                            .entry(f.name.clone())
                            .or_insert_with(|| (doc_uri.clone(), f.span, "fn".into()));
                        if f.name == src_name && (src_uri.is_empty() || doc_uri == src_uri) {
                            target_body = Some(f.body.clone());
                        }
                    }
                    Item::Impl(imp) => {
                        let detail = format!("impl {}", imp.target_ty.display_name());
                        for m in &imp.methods {
                            fn_defs
                                .entry(m.name.clone())
                                .or_insert_with(|| (doc_uri.clone(), m.span, detail.clone()));
                            if m.name == src_name && (src_uri.is_empty() || doc_uri == src_uri) {
                                target_body = Some(m.body.clone());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let Some(body) = target_body else {
            return json!([]);
        };
        let mut calls = Vec::new();
        collect_call_sites_block(&body, &mut calls);
        let mut grouped: BTreeMap<String, Vec<Span>> = BTreeMap::new();
        for (cname, sp) in calls {
            grouped.entry(cname).or_default().push(sp);
        }
        let mut outgoing = Vec::new();
        for (cname, spans) in grouped {
            if let Some((def_uri, def_span, detail)) = fn_defs.get(&cname) {
                let ranges: Vec<Value> = spans
                    .into_iter()
                    .map(|sp| {
                        let l0 = sp.line.saturating_sub(1);
                        let c0 = sp.col.saturating_sub(1);
                        json!({
                            "start": { "line": l0, "character": c0 },
                            "end": { "line": l0, "character": c0 + cname.len() }
                        })
                    })
                    .collect();
                outgoing.push(json!({
                    "to": Self::make_call_hierarchy_item(def_uri, &cname, *def_span, detail),
                    "fromRanges": ranges
                }));
            }
        }
        json!(outgoing)
    }

    pub(super) fn handle_signature_help(&self, params: &Value) -> Value {
        let Some(uri) = params.get("textDocument").and_then(|t| t.get("uri")).and_then(|u| u.as_str()) else {
            return Value::Null;
        };
        let Some(doc) = self.docs.get(uri) else {
            return Value::Null;
        };
        let line = params.get("position").and_then(|p| p.get("line")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let ch = params.get("position").and_then(|p| p.get("character")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let line_str = doc.text.lines().nth(line).unwrap_or("");
        let prefix: String = line_str.chars().take(ch).collect();

        // Walk backward from cursor to find the enclosing unclosed '(' and count commas at depth 0
        let bytes = prefix.as_bytes();
        let mut depth = 0i32;
        let mut active_param = 0usize;
        let mut open_paren = None;
        for idx in (0..bytes.len()).rev() {
            match bytes[idx] {
                b')' => depth += 1,
                b'(' => {
                    if depth == 0 {
                        open_paren = Some(idx);
                        break;
                    }
                    depth -= 1;
                }
                b',' if depth == 0 => active_param += 1,
                _ => {}
            }
        }
        let Some(lp) = open_paren else {
            return Value::Null;
        };
        let before = prefix[..lp].trim_end();
        let callee: String = before
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if callee.is_empty() {
            return Value::Null;
        }
        let Some(an) = self.analysis.get(uri) else {
            return Value::Null;
        };
        let Some(prog) = an.full_program.as_ref().or(an.raw_program.as_ref()) else {
            return Value::Null;
        };

        let mut sigs = Vec::new();
        for item in &prog.items {
            if let Item::Fn(f) = item {
                if f.name == callee {
                    let param_labels: Vec<String> = f
                        .params
                        .iter()
                        .map(|p| {
                            let io = if p.is_inout { "inout " } else { "" };
                            format!("{}{} {}", io, p.name, p.ty.display_name())
                        })
                        .collect();
                    let ret = f
                        .ret_ty
                        .as_ref()
                        .map(|r| format!(" {}", r.display_name()))
                        .unwrap_or_default();
                    let label = format!("fn {}({}){}", f.name, param_labels.join(", "), ret);
                    let mut doc_lines = Vec::new();
                    for req in &f.requires {
                        doc_lines.push(format!("`requires` contract verified statically (line {})", req.span.line));
                    }
                    for ens in &f.ensures {
                        doc_lines.push(format!("`ensures` postcondition verified (line {})", ens.span.line));
                    }
                    let param_objs: Vec<Value> = param_labels
                        .iter()
                        .map(|pl| json!({ "label": pl }))
                        .collect();
                    sigs.push(json!({
                        "label": label,
                        "documentation": { "kind": "markdown", "value": doc_lines.join("\n\n") },
                        "parameters": param_objs
                    }));
                }
            }
        }
        if sigs.is_empty() {
            return Value::Null;
        }
        json!({
            "signatures": sigs,
            "activeSignature": 0,
            "activeParameter": active_param
        })
    }

    pub(super) fn handle_workspace_symbol(&self, params: &Value) -> Value {
        let query = params
            .get("query")
            .and_then(|q| q.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut results = Vec::new();
        let mut seen_paths = BTreeSet::new();
        const MAX_SYMBOLS: usize = 250;

        let collect_from_program = |uri: &str, prog: &Program, results: &mut Vec<Value>| {
            for item in &prog.items {
                if results.len() >= MAX_SYMBOLS {
                    break;
                }
                let (name, kind, span) = match item {
                    Item::Fn(f) => (f.name.as_str(), 12u32, f.span),
                    Item::Record(r) => (r.name.as_str(), 23u32, r.span),
                    Item::Enum(e) => (e.name.as_str(), 10u32, e.span),
                    Item::Interface(i) => (i.name.as_str(), 11u32, i.span),
                    Item::TypeAlias(t) => (t.name.as_str(), 5u32, t.span),
                    Item::Const(c) => (c.name.as_str(), 14u32, c.span),
                    Item::Macro(m) => (m.name.as_str(), 12u32, m.span),
                    _ => continue,
                };
                if query.is_empty() || name.to_ascii_lowercase().contains(&query) {
                    let ln = span.line.saturating_sub(1);
                    let col = span.col.saturating_sub(1);
                    results.push(json!({
                        "name": name,
                        "kind": kind,
                        "location": {
                            "uri": uri,
                            "range": {
                                "start": { "line": ln, "character": col },
                                "end": { "line": ln, "character": col + name.len() }
                            }
                        }
                    }));
                }
            }
        };

        for (uri, an) in &self.analysis {
            if let Some(doc) = self.docs.get(uri) {
                if let Some(p) = &doc.path {
                    seen_paths.insert(std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()));
                }
            }
            let Some(prog) = an.raw_program.as_ref().or(an.full_program.as_ref()) else {
                continue;
            };
            collect_from_program(uri, prog, &mut results);
        }

        // Also scan unopened `.taut` files across workspace roots (bounded for fast Cmd+T lookup).
        if results.len() < MAX_SYMBOLS && !self.workspace_roots.is_empty() {
            let mut files = Vec::new();
            for root in &self.workspace_roots {
                collect_workspace_tn_files(root, &mut files, 256);
            }
            for fpath in files {
                if results.len() >= MAX_SYMBOLS {
                    break;
                }
                let canon = std::fs::canonicalize(&fpath).unwrap_or_else(|_| fpath.clone());
                if !seen_paths.insert(canon) {
                    continue;
                }
                let Ok(src) = std::fs::read_to_string(&fpath) else {
                    continue;
                };
                if let Ok(prog) = parse_with_file_id(&src, 0) {
                    let uri = path_to_uri(&fpath);
                    collect_from_program(&uri, &prog, &mut results);
                }
            }
        }
        Value::Array(results)
    }

}
