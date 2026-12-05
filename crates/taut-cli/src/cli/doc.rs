//! Contract-Aware Static API Documentation Generator (`taut doc`).
//!
//! Generates:
//!   - `index.html`: responsive dark-mode static docs with live client-side sidebar search,
//!     item category badges, formal contract sections (`requires`/`ensures`/`where`),
//!     `@domain.attr` badges, and `@ffi.repr(C)` / `@gpu.struct` byte-offset ABI layout tables.
//!   - `API.md`: GitHub-Flavored Markdown API reference.
//!   - `search-index.json`: machine-readable JSON symbol + contract index.

use super::common::load_and_parse;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use taut_syntax::{Attr, Expr, FnDecl, Item, LayoutEngine, Span, StructByteLayout, is_c_layout_attrs};

struct DocEntry {
    kind: &'static str,
    name: String,
    signature: String,
    doc_comment: String,
    attrs: Vec<String>,
    contracts: Vec<String>,
    details_md: String,
    details_html: String,
    layout: Option<StructByteLayout>,
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            other => out.push(other),
        }
    }
    out
}

fn snippet(src: &str, span: Span) -> String {
    if span.start < span.end && span.end <= src.len() {
        src[span.start..span.end]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        String::new()
    }
}

fn format_expr_src(src: &str, expr: &Expr) -> String {
    let s = snippet(src, expr.span);
    if !s.is_empty() {
        s
    } else {
        format!("{:?}", expr.kind)
    }
}

fn format_attr_list(src: &str, attrs: &[Attr]) -> Vec<String> {
    attrs
        .iter()
        .map(|a| {
            if a.args.is_empty() {
                format!("@{}", a.name)
            } else {
                let args: Vec<String> = a
                    .args
                    .iter()
                    .map(|arg| {
                        let v = format_expr_src(src, &arg.value);
                        match &arg.key {
                            Some(k) => format!("{} = {}", k, v),
                            None => v,
                        }
                    })
                    .collect();
                format!("@{}({})", a.name, args.join(", "))
            }
        })
        .collect()
}

/// Extracts contiguous leading `///` (or `//`) doc comment lines immediately above `span.start`
/// (skipping over preceding `@attr` lines attached to the item).
fn extract_leading_doc_comment(src: &str, span: Span) -> String {
    let pos = span.start.min(src.len());
    let prefix = &src[..pos];
    let mut lines: Vec<&str> = prefix.lines().collect();
    // If `pos` is mid-line, drop the partial declaration line itself.
    if !prefix.ends_with('\n') && !lines.is_empty() {
        lines.pop();
    }
    // Walk backwards skipping `@attr` lines attached directly above the declaration.
    while let Some(last) = lines.last() {
        let t = last.trim();
        if t.starts_with('@') {
            lines.pop();
        } else {
            break;
        }
    }
    let mut doc_lines = Vec::new();
    while let Some(last) = lines.pop() {
        let t = last.trim();
        if let Some(rest) = t.strip_prefix("///") {
            doc_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        } else if let Some(rest) = t.strip_prefix("//") {
            doc_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        } else {
            break;
        }
    }
    doc_lines.reverse();
    doc_lines.join("\n")
}

fn format_fn_signature(src: &str, f: &FnDecl) -> String {
    let tp = if f.type_params.is_empty() {
        String::new()
    } else {
        format!("[{}]", f.type_params.join(", "))
    };
    let ps: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let io = if p.is_inout { "inout " } else { "" };
            let var = if p.is_variadic { "..." } else { "" };
            let pred = p
                .predicate
                .as_ref()
                .map(|e| format!(" where {}", format_expr_src(src, e)))
                .unwrap_or_default();
            format!("{}{}{} {}{}", io, var, p.name, p.ty.display_name(), pred)
        })
        .collect();
    let rt = f
        .ret_ty
        .as_ref()
        .map(|t| format!(" {}", t.display_name()))
        .unwrap_or_default();
    let effs = f.declared_effects();
    let eff_str = if effs.is_empty() {
        String::new()
    } else {
        let mut plain: Vec<String> = Vec::new();
        let mut io_caps: Vec<String> = Vec::new();
        let mut has_io_caps = false;
        for e in effs {
            if e == "io[]" {
                has_io_caps = true;
            } else if let Some(inner) = e.strip_prefix("io[").and_then(|s| s.strip_suffix(']')) {
                has_io_caps = true;
                io_caps.push(inner.to_string());
            } else {
                plain.push(e);
            }
        }
        if has_io_caps {
            plain.push(format!("io[{}]", io_caps.join(", ")));
        }
        format!(" / {}", plain.join(", "))
    };
    let prefix = if f.is_pure {
        "pub pure fn"
    } else if f.is_async {
        "pub async fn"
    } else {
        "pub fn"
    };
    format!(
        "{} {}{}({}){}{}",
        prefix,
        f.name,
        tp,
        ps.join(", "),
        rt,
        eff_str
    )
}

fn render_layout_md(layout: &StructByteLayout) -> String {
    let mut s = format!(
        "**ABI Layout**: `size = {} B`, `align = {} B`{}\n\n| Field | Offset (B) | Size (B) | Align (B) |\n|---|---:|---:|---:|\n",
        layout.size,
        layout.align,
        if layout.is_packed { " (packed)" } else { "" }
    );
    for f in &layout.fields {
        s.push_str(&format!(
            "| `{}` | {} | {} | {} |\n",
            f.name, f.byte_offset, f.byte_size, f.align
        ));
    }
    s.push('\n');
    s
}

fn render_layout_html(layout: &StructByteLayout) -> String {
    let mut rows = String::new();
    for f in &layout.fields {
        rows.push_str(&format!(
            "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td></tr>",
            html_escape(&f.name),
            f.byte_offset,
            f.byte_size,
            f.align
        ));
    }
    format!(
        "<div class='abi-box'><strong>ABI Layout:</strong> <code>size = {} B</code>, <code>align = {} B</code>{}<table><thead><tr><th>Field</th><th>Offset</th><th>Size</th><th>Align</th></tr></thead><tbody>{}</tbody></table></div>",
        layout.size,
        layout.align,
        if layout.is_packed { " (packed)" } else { "" },
        rows
    )
}

pub(crate) fn cmd_doc(args: &[String]) -> ExitCode {
    let mut target_opt: Option<&str> = None;
    let mut out_dir = PathBuf::from("target/taut-doc");
    let mut format = "both";
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--format" if i + 1 < args.len() => {
                format = args[i + 1].as_str();
                i += 2;
            }
            s if !s.starts_with('-') && target_opt.is_none() => {
                target_opt = Some(s);
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(target) = target_opt else {
        eprintln!("usage: taut doc <file.taut|pkg_dir> [-o <out_dir>] [--format md|html|both]");
        return ExitCode::from(2);
    };
    let prog = match load_and_parse(target) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("failed to create `{}`: {}", out_dir.display(), e);
        return ExitCode::from(1);
    }

    let target_canon = fs::canonicalize(target)
        .unwrap_or_else(|_| PathBuf::from(target))
        .to_string_lossy()
        .to_string();
    let target_fid: Option<u32> = prog
        .source_files
        .iter()
        .position(|sf| sf == &target_canon)
        .map(|idx| idx as u32);

    let file_sources: Vec<String> = prog
        .source_files
        .iter()
        .map(|sf| fs::read_to_string(sf).unwrap_or_default())
        .collect();
    let src_for = |fid: u32| -> &str {
        file_sources
            .get(fid as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    };

    let layout_engine = LayoutEngine::from_program(&prog);

    // Group public `impl` methods by target type name.
    let mut impl_methods: BTreeMap<String, Vec<(&FnDecl, String)>> = BTreeMap::new();
    for item in &prog.items {
        if let Item::Impl(imp) = item {
            if let Some(tfid) = target_fid {
                if imp.span.file_id != tfid {
                    continue;
                }
            }
            let s = src_for(imp.span.file_id);
            for m in &imp.methods {
                if m.is_pub && !m.is_test {
                    let mdoc = extract_leading_doc_comment(s, m.span);
                    impl_methods
                        .entry(imp.target_ty.display_name())
                        .or_default()
                        .push((m, mdoc));
                }
            }
        }
    }

    let mut entries: Vec<DocEntry> = Vec::new();
    for item in &prog.items {
        let fid = match item {
            Item::TypeAlias(d) => d.span.file_id,
            Item::Record(d) => d.span.file_id,
            Item::Enum(d) => d.span.file_id,
            Item::Interface(d) => d.span.file_id,
            Item::Fn(d) => d.span.file_id,
            Item::Const(d) => d.span.file_id,
            Item::AttrDecl(d) => d.span.file_id,
            _ => 0,
        };
        if let Some(tfid) = target_fid {
            if fid != tfid {
                continue;
            }
        }
        let s = src_for(fid);

        match item {
            Item::TypeAlias(ta) if ta.is_pub => {
                let mut contracts = Vec::new();
                let pred_str = if let Some(pred) = &ta.predicate {
                    let ps = format_expr_src(s, pred);
                    contracts.push(format!("where {}", ps));
                    format!(" where {}", ps)
                } else {
                    String::new()
                };
                let tp = if ta.type_params.is_empty() {
                    String::new()
                } else {
                    format!("[{}]", ta.type_params.join(", "))
                };
                entries.push(DocEntry {
                    kind: "type",
                    name: ta.name.clone(),
                    signature: format!(
                        "pub type {}{} = {}{}",
                        ta.name,
                        tp,
                        ta.base.display_name(),
                        pred_str
                    ),
                    doc_comment: extract_leading_doc_comment(s, ta.span),
                    attrs: Vec::new(),
                    contracts,
                    details_md: String::new(),
                    details_html: String::new(),
                    layout: None,
                });
            }
            Item::Const(c) if c.is_pub => {
                let val_s = format_expr_src(s, &c.value);
                entries.push(DocEntry {
                    kind: "const",
                    name: c.name.clone(),
                    signature: format!("pub const {} {} = {}", c.name, c.ty.display_name(), val_s),
                    doc_comment: extract_leading_doc_comment(s, c.span),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    details_md: String::new(),
                    details_html: String::new(),
                    layout: None,
                });
            }
            Item::AttrDecl(ad) if ad.is_pub => {
                entries.push(DocEntry {
                    kind: "attr",
                    name: ad.name.clone(),
                    signature: format!("pub attr {}", ad.name),
                    doc_comment: extract_leading_doc_comment(s, ad.span),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    details_md: String::new(),
                    details_html: String::new(),
                    layout: None,
                });
            }
            Item::Record(r) if r.is_pub => {
                let mut contracts = Vec::new();
                let mut d_md = String::new();
                let mut d_html = String::from("<ul>");
                for fl in &r.fields {
                    let fpred = fl
                        .predicate
                        .as_ref()
                        .map(|e| {
                            let es = format_expr_src(s, e);
                            contracts.push(format!("field `{}` where {}", fl.name, es));
                            format!(" `where {}`", es)
                        })
                        .unwrap_or_default();
                    d_md.push_str(&format!("- `{}`: `{}`{}\n", fl.name, fl.ty.display_name(), fpred));
                    d_html.push_str(&format!(
                        "<li><code>{}</code>: <code>{}</code>{}</li>",
                        html_escape(&fl.name),
                        html_escape(&fl.ty.display_name()),
                        if let Some(e) = &fl.predicate {
                            format!(
                                " <span class='contract-pill'>where {}</span>",
                                html_escape(&format_expr_src(s, e))
                            )
                        } else {
                            String::new()
                        }
                    ));
                }
                d_html.push_str("</ul>");
                for wc in &r.where_clauses {
                    contracts.push(format!("where {}", format_expr_src(s, wc)));
                }
                if let Some(ms) = impl_methods.get(&r.name) {
                    d_md.push_str("\n**Methods**:\n");
                    d_html.push_str("<div class='methods'><strong>Methods</strong><ul>");
                    for (m, mdoc) in ms {
                        let msig = format_fn_signature(s, m);
                        d_md.push_str(&format!("- `{}`", msig));
                        if !mdoc.is_empty() {
                            d_md.push_str(&format!(" — {}", mdoc.replace('\n', " ")));
                        }
                        d_md.push('\n');
                        d_html.push_str(&format!("<li><code>{}</code></li>", html_escape(&msig)));
                    }
                    d_html.push_str("</ul></div>");
                }
                let layout = if is_c_layout_attrs(&r.attrs) {
                    layout_engine.struct_layout(&r.name)
                } else {
                    None
                };
                let tp = if r.type_params.is_empty() {
                    String::new()
                } else {
                    format!("[{}]", r.type_params.join(", "))
                };
                entries.push(DocEntry {
                    kind: "record",
                    name: r.name.clone(),
                    signature: format!("pub record {}{}", r.name, tp),
                    doc_comment: extract_leading_doc_comment(s, r.span),
                    attrs: format_attr_list(s, &r.attrs),
                    contracts,
                    details_md: d_md,
                    details_html: d_html,
                    layout,
                });
            }
            Item::Enum(e) if e.is_pub => {
                let vars: Vec<String> = e
                    .variants
                    .iter()
                    .map(|v| {
                        if v.fields.is_empty() {
                            v.name.clone()
                        } else {
                            let ps: Vec<String> =
                                v.fields.iter().map(|f| f.ty.display_name()).collect();
                            format!("{}({})", v.name, ps.join(", "))
                        }
                    })
                    .collect();
                let d_md = format!("Variants: `{}`\n", vars.join(" | "));
                let d_html = format!(
                    "<p>Variants: <code>{}</code></p>",
                    html_escape(&vars.join(" | "))
                );
                let tp = if e.type_params.is_empty() {
                    String::new()
                } else {
                    format!("[{}]", e.type_params.join(", "))
                };
                entries.push(DocEntry {
                    kind: "enum",
                    name: e.name.clone(),
                    signature: format!("pub enum {}{}", e.name, tp),
                    doc_comment: extract_leading_doc_comment(s, e.span),
                    attrs: format_attr_list(s, &e.attrs),
                    contracts: Vec::new(),
                    details_md: d_md,
                    details_html: d_html,
                    layout: None,
                });
            }
            Item::Interface(iface) if iface.is_pub => {
                let mut d_md = String::new();
                let mut d_html = String::from("<ul>");
                for m in &iface.methods {
                    let ps: Vec<String> = m
                        .params
                        .iter()
                        .map(|p| format!("{} {}", p.name, p.ty.display_name()))
                        .collect();
                    let rt = m
                        .ret_ty
                        .as_ref()
                        .map(|t| format!(" {}", t.display_name()))
                        .unwrap_or_default();
                    let msig = format!("fn {}({}){}", m.name, ps.join(", "), rt);
                    d_md.push_str(&format!("- `{}`\n", msig));
                    d_html.push_str(&format!("<li><code>{}</code></li>", html_escape(&msig)));
                }
                d_html.push_str("</ul>");
                entries.push(DocEntry {
                    kind: "interface",
                    name: iface.name.clone(),
                    signature: format!("pub interface {}", iface.name),
                    doc_comment: extract_leading_doc_comment(s, iface.span),
                    attrs: Vec::new(),
                    contracts: Vec::new(),
                    details_md: d_md,
                    details_html: d_html,
                    layout: None,
                });
            }
            Item::Fn(f) if f.is_pub && !f.is_test => {
                let mut contracts = Vec::new();
                for req in &f.requires {
                    contracts.push(format!("requires {}", format_expr_src(s, req)));
                }
                for ens in &f.ensures {
                    contracts.push(format!("ensures {}", format_expr_src(s, ens)));
                }
                entries.push(DocEntry {
                    kind: "fn",
                    name: f.name.clone(),
                    signature: format_fn_signature(s, f),
                    doc_comment: extract_leading_doc_comment(s, f.span),
                    attrs: format_attr_list(s, &f.attrs),
                    contracts,
                    details_md: String::new(),
                    details_html: String::new(),
                    layout: None,
                });
            }
            _ => {}
        }
    }

    // Build Markdown (`API.md`)
    let mut md = format!("# Taut API Reference — `{}`\n\n", target);
    for e in &entries {
        md.push_str(&format!("### `{}`\n\n", e.signature));
        if !e.attrs.is_empty() {
            md.push_str(&format!("Attributes: `{}`\n\n", e.attrs.join("` `")));
        }
        if !e.doc_comment.is_empty() {
            md.push_str(&format!("{}\n\n", e.doc_comment));
        }
        if !e.contracts.is_empty() {
            md.push_str("**Contracts**:\n");
            for c in &e.contracts {
                md.push_str(&format!("- `{}`\n", c));
            }
            md.push('\n');
        }
        if !e.details_md.is_empty() {
            md.push_str(&e.details_md);
            md.push('\n');
        }
        if let Some(ref lay) = e.layout {
            md.push_str(&render_layout_md(lay));
        }
    }

    // Build Interactive Static HTML (`index.html`)
    let mut sidebar = String::new();
    let mut sections = String::new();
    let mut json_entries = Vec::with_capacity(entries.len());
    for (idx, e) in entries.iter().enumerate() {
        let anchor = format!("item-{}-{}", idx, e.name);
        sidebar.push_str(&format!(
            "<a class='nav-item' data-search='{} {} {}' href='#{}'><span class='nav-kind kind-{}'>{}</span> {}</a>\n",
            html_escape(&e.name.to_lowercase()),
            html_escape(e.kind),
            html_escape(&e.contracts.join(" ").to_lowercase()),
            html_escape(&anchor),
            e.kind,
            e.kind,
            html_escape(&e.name)
        ));
        let attr_html = if e.attrs.is_empty() {
            String::new()
        } else {
            format!(
                "<div class='attrs'>{}</div>",
                e.attrs
                    .iter()
                    .map(|a| format!("<span class='attr-pill'>{}</span>", html_escape(a)))
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        };
        let doc_html = if e.doc_comment.is_empty() {
            String::new()
        } else {
            format!(
                "<p class='doc'>{}</p>",
                html_escape(&e.doc_comment).replace('\n', "<br/>")
            )
        };
        let contract_html = if e.contracts.is_empty() {
            String::new()
        } else {
            format!(
                "<div class='contracts'><strong>Verified Contracts</strong><ul>{}</ul></div>",
                e.contracts
                    .iter()
                    .map(|c| format!("<li><code>{}</code></li>", html_escape(c)))
                    .collect::<Vec<_>>()
                    .join("")
            )
        };
        let layout_html = e
            .layout
            .as_ref()
            .map(render_layout_html)
            .unwrap_or_default();

        sections.push_str(&format!(
            "<section class='item' id='{}' data-kind='{}' data-search='{} {} {}'>\
             <div class='item-head'><span class='badge kind-{}'>{}</span>{}</div>\
             <h3><code>{}</code></h3>\
             {}{}{}{}\
             </section>\n",
            html_escape(&anchor),
            e.kind,
            html_escape(&e.name.to_lowercase()),
            html_escape(&e.signature.to_lowercase()),
            html_escape(&e.contracts.join(" ").to_lowercase()),
            e.kind,
            e.kind,
            attr_html,
            html_escape(&e.signature),
            doc_html,
            contract_html,
            e.details_html,
            layout_html
        ));

        let c_json: Vec<String> = e
            .contracts
            .iter()
            .map(|c| format!("\"{}\"", json_escape(c)))
            .collect();
        json_entries.push(format!(
            "  {{\"kind\":\"{}\",\"name\":\"{}\",\"signature\":\"{}\",\"doc\":\"{}\",\"contracts\":[{}]}}",
            e.kind,
            json_escape(&e.name),
            json_escape(&e.signature),
            json_escape(&e.doc_comment),
            c_json.join(",")
        ));
    }

    if format == "md" || format == "both" {
        let _ = fs::write(out_dir.join("API.md"), &md);
    }
    if format == "html" || format == "both" {
        let html = format!(
            "<!doctype html>\n<html lang='en'><head><meta charset='utf-8'><title>Taut Docs: {t}</title>\n\
             <style>\n\
             :root{{--bg:#0b1120;--panel:#111c33;--card:#1e293b;--border:#334155;--text:#e2e8f0;--accent:#38bdf8;--muted:#94a3b8;}}\n\
             *{{box-sizing:border-box}}body{{margin:0;display:flex;min-height:100vh;font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text)}}\n\
             aside{{width:280px;flex-shrink:0;background:var(--panel);border-right:1px solid var(--border);padding:1rem;position:sticky;top:0;height:100vh;overflow:auto}}\n\
             aside input{{width:100%;padding:.55rem .75rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);color:var(--text);margin-bottom:.75rem}}\n\
             .nav-item{{display:block;padding:.35rem .5rem;color:var(--text);text-decoration:none;border-radius:6px;font-size:.9rem;margin:2px 0}}\n\
             .nav-item:hover{{background:var(--card)}}.nav-kind{{font-size:.7rem;padding:1px 6px;border-radius:999px;background:#0284c7;color:#fff;margin-right:6px}}\n\
             main{{flex:1;max-width:960px;padding:2rem;margin:0 auto}}h1{{color:var(--accent);margin-top:0}}\n\
             .item{{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:1.1rem 1.3rem;margin:1rem 0}}\n\
             .item-head{{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap;margin-bottom:.4rem}}\n\
             .badge{{background:#0284c7;color:#fff;font-size:.75rem;padding:2px 9px;border-radius:999px;font-weight:600}}\n\
             .kind-record{{background:#7c3aed}}.kind-enum{{background:#0d9488}}.kind-type{{background:#d97706}}.kind-interface{{background:#db2777}}\n\
             .attr-pill,.contract-pill{{font-size:.75rem;background:#0f172a;border:1px solid #475569;padding:2px 7px;border-radius:6px;color:#7dd3fc}}\n\
             .doc{{color:#cbd5e1;line-height:1.55}}.contracts{{background:#0f172a;border-left:3px solid #22c55e;padding:.6rem .9rem;border-radius:6px;margin:.6rem 0}}\n\
             .abi-box{{background:#0f172a;border-left:3px solid #f59e0b;padding:.6rem .9rem;border-radius:6px;margin:.6rem 0}}\n\
             table{{width:100%;border-collapse:collapse;margin-top:.5rem;font-size:.85rem}}th,td{{text-align:left;padding:4px 8px;border-bottom:1px solid var(--border)}}\n\
             code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#f8fafc}}\n\
             </style></head><body>\n\
             <aside><strong>Taut API</strong><input id='q' type='search' placeholder='Filter symbols &amp; contracts…'/>{sidebar}</aside>\n\
             <main><h1>Taut API Reference: {t}</h1><p style='color:var(--muted)'>{cnt} public item(s)</p>{sections}</main>\n\
             <script>const q=document.getElementById('q');q.addEventListener('input',()=>{{const v=q.value.trim().toLowerCase();document.querySelectorAll('.nav-item,.item').forEach(el=>{{el.style.display=!v||el.dataset.search.includes(v)?'':'none';}});}});</script>\n\
             </body></html>\n",
            t = html_escape(target),
            cnt = entries.len(),
            sidebar = sidebar,
            sections = sections
        );
        let _ = fs::write(out_dir.join("index.html"), html);
    }
    let search_json = format!("[\n{}\n]\n", json_entries.join(",\n"));
    let _ = fs::write(out_dir.join("search-index.json"), search_json);

    println!(
        "Generated Taut API docs ({} public item(s)) -> `{}`",
        entries.len(),
        out_dir.display()
    );
    ExitCode::SUCCESS
}
