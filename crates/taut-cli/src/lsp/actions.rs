use super::format::{format_expanded_impl, format_fn_sig};
use super::protocol::compute_import_insert_pos;
use super::LspServer;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use taut_syntax::Item;

impl LspServer {
    pub(super) fn handle_formatting(&self, params: &Value) -> Value {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(|u| u.as_str())
        else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let formatted = crate::cli::tools::format_taut_source(&doc.text);
        if formatted == doc.text {
            return json!([]);
        }
        let line_count = doc.text.lines().count() as u32;
        json!([
            {
                "range": {
                    "start": { "line": 0, "character": 0 },
                    "end": { "line": line_count + 1, "character": 0 }
                },
                "newText": formatted
            }
        ])
    }


    pub(super) fn handle_code_action(&self, params: &Value) -> Value {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(|u| u.as_str())
        else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let Some(analyzed) = self.analysis.get(uri) else {
            return json!([]);
        };
        if analyzed.parse_error.is_some() {
            return json!([]);
        }
        let Some(rep) = analyzed.report.as_ref() else {
            return json!([]);
        };
        let req_start_line = params
            .pointer("/range/start/line")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let req_end_line = params
            .pointer("/range/end/line")
            .and_then(|v| v.as_u64())
            .unwrap_or(u64::MAX) as usize;
        let lines: Vec<&str> = doc.text.lines().collect();
        let mut actions: Vec<Value> = Vec::new();
        let mut suggested_imports: BTreeSet<String> = BTreeSet::new();

        for d in &rep.diagnostics {
            let dl = d.span.line.saturating_sub(1);
            if dl < req_start_line || dl > req_end_line {
                continue;
            }
            let Some(&line_str) = lines.get(dl) else {
                continue;
            };
            // Quick Fix 0: `E0216` unimported stdlib domain attribute -> auto-insert `import std.<domain>`!
            if d.code == "E0216" {
                if let Some(after_at) = d.message.split("`@").nth(1) {
                    let attr_name = after_at.split('`').next().unwrap_or("");
                    let import_stmt = if attr_name.starts_with("gpu.") {
                        Some("import std.nn.gpu")
                    } else if attr_name.starts_with("mem.") {
                        Some("import std.mem")
                    } else if attr_name.starts_with("ffi.") {
                        Some("import std.ffi")
                    } else if attr_name.starts_with("verify.") {
                        Some("import std.verify")
                    } else if attr_name.starts_with("evolve.") {
                        Some("import std.evolve")
                    } else if attr_name.starts_with("lock.") {
                        Some("import std.lock")
                    } else if attr_name.starts_with("sync.") {
                        Some("import std.sync.topology as sync")
                    } else if attr_name.starts_with("web.") {
                        Some("import std.web.app as web")
                    } else if attr_name.starts_with("db.") {
                        Some("import std.db.ddl as db")
                    } else {
                        None
                    };
                    if let Some(imp) = import_stmt {
                        if suggested_imports.insert(imp.to_string())
                            && !lines.iter().any(|l| l.trim() == imp)
                        {
                            let (insert_line, new_text) = compute_import_insert_pos(&lines, imp);
                            actions.push(json!({
                                "title": format!("Add `{}`", imp),
                                "kind": "quickfix",
                                "isPreferred": true,
                                "edit": {
                                    "changes": {
                                        uri: [{
                                            "range": {
                                                "start": { "line": insert_line, "character": 0 },
                                                "end": { "line": insert_line, "character": 0 }
                                            },
                                            "newText": new_text
                                        }]
                                    }
                                }
                            }));
                        }
                    }
                }
            }
            // Quick Fix 1: `E0410` narrowing cast `expr as T` -> `expr as? T` or `refine_cast[T](expr)`
            if d.code == "E0410" {
                if let Some(as_pos) = line_str.find(" as ") {
                    let fixed_try = format!(
                        "{} as? {}",
                        &line_str[..as_pos],
                        &line_str[as_pos + 4..]
                    );
                    actions.push(json!({
                        "title": "Convert narrowing cast to fallible `as?` (returns Result)",
                        "kind": "quickfix",
                        "isPreferred": true,
                        "edit": {
                            "changes": {
                                uri: [{
                                    "range": {
                                        "start": { "line": dl, "character": 0 },
                                        "end": { "line": dl, "character": line_str.len() }
                                    },
                                    "newText": fixed_try
                                }]
                            }
                        }
                    }));
                    let rhs_ty = line_str[as_pos + 4..].trim();
                    let lhs_part = &line_str[..as_pos];
                    let (prefix, expr_str) = if let Some(eq_idx) = lhs_part.rfind('=') {
                        (&lhs_part[..=eq_idx], lhs_part[eq_idx + 1..].trim())
                    } else {
                        ("", lhs_part.trim())
                    };
                    let fixed_rc = if prefix.is_empty() {
                        format!(
                            "{}refine_cast[{}]({})",
                            &line_str[..line_str.len() - line_str.trim_start().len()],
                            rhs_ty,
                            expr_str
                        )
                    } else {
                        format!("{} refine_cast[{}]({})", prefix, rhs_ty, expr_str)
                    };
                    actions.push(json!({
                        "title": format!("Convert to subtype-dependent `refine_cast[{}]({})`", rhs_ty, expr_str),
                        "kind": "quickfix",
                        "edit": {
                            "changes": {
                                uri: [{
                                    "range": {
                                        "start": { "line": dl, "character": 0 },
                                        "end": { "line": dl, "character": line_str.len() }
                                    },
                                    "newText": fixed_rc
                                }]
                            }
                        }
                    }));
                }
            }
            // Quick Fix 2: `E0420` direct field mutation on invariant record -> wrap in `mutate <var> { ... }`
            if d.code == "E0420" {
                let indent_len = line_str.len() - line_str.trim_start().len();
                let indent = &line_str[..indent_len];
                let trimmed = line_str.trim();
                if let Some(dot_idx) = trimmed.find('.') {
                    let var_name = trimmed[..dot_idx].trim();
                    if !var_name.is_empty() {
                        let wrapped = format!(
                            "{}mutate {} {{\n{}    {}\n{}}}",
                            indent, var_name, indent, trimmed, indent
                        );
                        actions.push(json!({
                            "title": format!("Wrap invariant mutation in `mutate {} {{ ... }}`", var_name),
                            "kind": "quickfix",
                            "isPreferred": true,
                            "edit": {
                                "changes": {
                                    uri: [{
                                        "range": {
                                            "start": { "line": dl, "character": 0 },
                                            "end": { "line": dl, "character": line_str.len() }
                                        },
                                        "newText": wrapped
                                    }]
                                }
                            }
                        }));
                    }
                }
            }
            // Quick Fix 3: Counterexample-to-Test — synthesize a runnable `test fn` from Z3 counterexample
            if !d.counterexample.is_empty() {
                let prog = self
                    .analysis
                    .get(uri)
                    .and_then(|a| a.full_program.as_ref().or(a.raw_program.as_ref()));
                let repro_src = taut_verify::emit_repro_test_from_diagnostics(
                    uri,
                    prog,
                    std::slice::from_ref(d),
                );
                let end_line = lines.len();
                let insert_text = format!("\n{}", repro_src);
                actions.push(json!({
                    "title": format!("Generate Z3 counterexample unit test for `{}`", d.code),
                    "kind": "quickfix",
                    "edit": {
                        "changes": {
                            uri: [{
                                "range": {
                                    "start": { "line": end_line, "character": 0 },
                                    "end": { "line": end_line, "character": 0 }
                                },
                                "newText": insert_text
                            }]
                        }
                    }
                }));
            }
        }
        json!(actions)
    }


    pub(super) fn handle_expand_macro(&self, params: &Value) -> Value {
        let uri_opt = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(|u| u.as_str())
            .or_else(|| params.get("uri").and_then(|u| u.as_str()));
        let Some(uri) = uri_opt else {
            return Value::Null;
        };
        let line0 = params
            .get("position")
            .and_then(|p| p.get("line"))
            .and_then(|l| l.as_u64())
            .or_else(|| params.get("line").and_then(|l| l.as_u64()))
            .unwrap_or(0) as usize;
        let target_line = line0 + 1;
        let Some(an) = self.analysis.get(uri) else {
            return Value::Null;
        };
        let (Some(raw), Some(full)) = (&an.raw_program, &an.full_program) else {
            return Value::Null;
        };

        let raw_impl_keys: BTreeSet<(String, Option<String>)> = raw
            .items
            .iter()
            .filter_map(|it| match it {
                Item::Impl(im) => Some((
                    im.target_ty.display_name(),
                    im.interface.as_ref().map(|i| i.display_name()),
                )),
                _ => None,
            })
            .collect();

        // Find Record / Enum with `@derive(...)` or `MacroCall` closest to `target_line`.
        let mut target_type_name: Option<String> = None;
        let mut target_kind = "macro";
        let mut best_dist = usize::MAX;
        for item in &raw.items {
            match item {
                Item::Record(r) if r.attrs.iter().any(|a| a.name == "derive") => {
                    let dist = r.span.line.abs_diff(target_line);
                    if dist <= best_dist {
                        best_dist = dist;
                        target_type_name = Some(r.name.clone());
                        target_kind = "derive";
                    }
                }
                Item::Enum(e) if e.attrs.iter().any(|a| a.name == "derive") => {
                    let dist = e.span.line.abs_diff(target_line);
                    if dist <= best_dist {
                        best_dist = dist;
                        target_type_name = Some(e.name.clone());
                        target_kind = "derive";
                    }
                }
                Item::MacroCall { name, span, .. } => {
                    let dist = span.line.abs_diff(target_line);
                    if dist <= best_dist {
                        best_dist = dist;
                        target_type_name = Some(format!("{}!", name));
                        target_kind = "macro";
                    }
                }
                _ => {}
            }
        }

        let mut expanded_blocks = Vec::new();
        let mut impl_count = 0usize;
        if target_kind == "derive" {
            if let Some(ref ty_name) = target_type_name {
                for item in &full.items {
                    if let Item::Impl(im) = item {
                        let tdisp = im.target_ty.display_name();
                        let base = tdisp.split('[').next().unwrap_or(&tdisp);
                        let key = (
                            tdisp.clone(),
                            im.interface.as_ref().map(|i| i.display_name()),
                        );
                        if base == ty_name && !raw_impl_keys.contains(&key) {
                            impl_count += 1;
                            expanded_blocks.push(format_expanded_impl(im));
                        }
                    }
                }
            }
        } else {
            let raw_fn_names: BTreeSet<String> = raw
                .items
                .iter()
                .filter_map(|it| match it {
                    Item::Fn(f) => Some(f.name.clone()),
                    _ => None,
                })
                .collect();
            for item in &full.items {
                match item {
                    Item::Impl(im) => {
                        let key = (
                            im.target_ty.display_name(),
                            im.interface.as_ref().map(|i| i.display_name()),
                        );
                        if !raw_impl_keys.contains(&key) {
                            impl_count += 1;
                            expanded_blocks.push(format_expanded_impl(im));
                        }
                    }
                    Item::Fn(f)
                        if (f.span.file_id == 0 || f.span.file_id == an.active_file_id)
                            && !raw_fn_names.contains(&f.name) =>
                    {
                        impl_count += 1;
                        expanded_blocks.push(format!("{} {{ ... }}", format_fn_sig(f)));
                    }
                    _ => {}
                }
            }
        }

        let label = target_type_name.unwrap_or_else(|| "expansion".into());
        let body = if expanded_blocks.is_empty() {
            format!("// No generated items found for `{}`\n", label)
        } else {
            format!(
                "// Expanded {} generated item(s) for `{}`\n\n{}\n",
                impl_count,
                label,
                expanded_blocks.join("\n\n")
            )
        };
        json!({
            "name": label,
            "kind": target_kind,
            "implCount": impl_count,
            "expanded": body
        })
    }

}
