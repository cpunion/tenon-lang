//! Taut Language Server Protocol (LSP) implementation over JSON-RPC 2.0 stdio.
//!
//! Zero external LSP dependencies — uses `taut-syntax` (parser, project/module loader with
//! unsaved-buffer overlays, layout engine), `taut-verify` (L0 + L1 Z3 Fail-Closed checker),
//! and `serde_json` already in the workspace.
//!
//! Supported LSP capabilities:
//! - `textDocument/didOpen`, `didChange`, `didSave`, `didClose`
//! - `textDocument/publishDiagnostics` (syntax + L0/L1 formal verification + counterexamples)
//! - `textDocument/hover` (signatures, `where`/`requires`/`ensures`, `@ffi.repr(C)`/`@ffi.packed` byte layout, proof counts)
//! - `textDocument/definition` (same-file and cross-package symbol definitions)
//! - `textDocument/completion` (keywords, primitive/SIMD types, in-scope items, `@attr`, and `.` member/package completion)
//! - `textDocument/documentSymbol` (outline hierarchy)
//! - `textDocument/formatting` (canonical `taut fmt`)

use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use taut_syntax::{
    Attr, AttrDecl, BitfieldDecl, Block, ConstDecl, EnumDecl, Expr, ExprKind, FnDecl,
    InterfaceDecl, InterfaceMethodDecl, Item, LayoutEngine, LoadMode, MacroDecl, Program,
    RecordDecl, ScalarKind, Span, Stmt, TypeAliasDecl, TypeExpr, UnionDecl,
    load_package_with_overlays, parse_with_file_id,
};
use taut_verify::{CheckReport, IncrementalDb, ProofTier};

pub fn run_lsp_stdio() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    let mut server = LspServer::new();
    let ok = server.run_loop(&mut reader, &mut writer);
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[derive(Debug, Clone)]
struct OpenDoc {
    path: Option<PathBuf>,
    text: String,
}

#[derive(Debug, Clone)]
struct AnalyzedDoc {
    raw_program: Option<Program>,
    full_program: Option<Program>,
    active_file_id: u32,
    report: Option<CheckReport>,
    verify_ms: u64,
    parse_error: Option<(usize, usize, String)>,
}

struct LspServer {
    docs: BTreeMap<String, OpenDoc>,
    analysis: BTreeMap<String, AnalyzedDoc>,
    workspace_roots: Vec<PathBuf>,
    db: IncrementalDb,
    shutdown_requested: bool,
}

impl LspServer {
    fn new() -> Self {
        Self {
            docs: BTreeMap::new(),
            analysis: BTreeMap::new(),
            workspace_roots: Vec::new(),
            db: IncrementalDb::new(),
            shutdown_requested: false,
        }
    }

    fn run_loop<R: BufRead, W: Write>(&mut self, reader: &mut R, writer: &mut W) -> bool {
        loop {
            let msg = match read_lsp_message(reader) {
                Ok(Some(v)) => v,
                Ok(None) => return true,
                Err(_) => return false,
            };

            let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
            let id = msg.get("id").cloned();
            let params = msg.get("params").cloned().unwrap_or(Value::Null);

            match method {
                "initialize" => {
                    self.workspace_roots.clear();
                    if let Some(folders) = params.get("workspaceFolders").and_then(|f| f.as_array()) {
                        for f in folders {
                            if let Some(u) = f.get("uri").and_then(|u| u.as_str()) {
                                if let Some(p) = uri_to_path(u) {
                                    if !self.workspace_roots.contains(&p) {
                                        self.workspace_roots.push(p);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(u) = params.get("rootUri").and_then(|u| u.as_str()) {
                        if let Some(p) = uri_to_path(u) {
                            if !self.workspace_roots.contains(&p) {
                                self.workspace_roots.push(p);
                            }
                        }
                    } else if let Some(rp) = params.get("rootPath").and_then(|u| u.as_str()) {
                        let p = PathBuf::from(rp);
                        if !self.workspace_roots.contains(&p) {
                            self.workspace_roots.push(p);
                        }
                    }
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": {
                            "capabilities": {
                                "textDocumentSync": {
                                    "openClose": true,
                                    "change": 1,
                                    "save": { "includeText": true }
                                },
                                "hoverProvider": true,
                                "definitionProvider": true,
                                "implementationProvider": true,
                                "callHierarchyProvider": true,
                                "completionProvider": {
                                    "triggerCharacters": [".", "@", "!"]
                                },
                                "documentSymbolProvider": true,
                                "documentFormattingProvider": true,
                                "documentHighlightProvider": true,
                                "foldingRangeProvider": true,
                                "inlayHintProvider": true,
                                "codeActionProvider": true,
                                "referencesProvider": true,
                                "renameProvider": true,
                                "signatureHelpProvider": {
                                    "triggerCharacters": ["(", ","]
                                },
                                "workspaceSymbolProvider": true,
                                "codeLensProvider": {
                                    "resolveProvider": false
                                },
                                "semanticTokensProvider": {
                                    "legend": {
                                        "tokenTypes": [
                                            "keyword", "type", "function", "variable",
                                            "number", "string", "operator", "macro"
                                        ],
                                        "tokenModifiers": ["declaration", "readonly", "ghost"]
                                    },
                                    "full": true
                                }
                            },
                            "serverInfo": {
                                "name": "taut-lsp",
                                "version": env!("CARGO_PKG_VERSION")
                            }
                        }
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "initialized" => {}
                "shutdown" => {
                    self.shutdown_requested = true;
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": Value::Null
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "exit" => {
                    return self.shutdown_requested;
                }
                "textDocument/didOpen" => {
                    if let Some(td) = params.get("textDocument") {
                        let uri = td.get("uri").and_then(|u| u.as_str()).unwrap_or("").to_string();
                        let text = td.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string();
                        let path = uri_to_path(&uri);
                        self.docs.insert(
                            uri.clone(),
                            OpenDoc { path, text },
                        );
                        self.analyze_and_publish(&uri, writer);
                    }
                }
                "textDocument/didChange" => {
                    if let Some(uri) = params
                        .get("textDocument")
                        .and_then(|t| t.get("uri"))
                        .and_then(|u| u.as_str())
                    {
                        if let Some(changes) = params.get("contentChanges").and_then(|c| c.as_array()) {
                            if let Some(last) = changes.last() {
                                if let Some(text) = last.get("text").and_then(|t| t.as_str()) {
                                    if let Some(doc) = self.docs.get_mut(uri) {
                                        doc.text = text.to_string();
                                    } else {
                                        self.docs.insert(
                                            uri.to_string(),
                                            OpenDoc {
                                                path: uri_to_path(uri),
                                                text: text.to_string(),
                                            },
                                        );
                                    }
                                    self.analyze_and_publish(uri, writer);
                                }
                            }
                        }
                    }
                }
                "textDocument/didSave" => {
                    if let Some(uri) = params
                        .get("textDocument")
                        .and_then(|t| t.get("uri"))
                        .and_then(|u| u.as_str())
                    {
                        if let Some(text) = params.get("text").and_then(|t| t.as_str()) {
                            if let Some(doc) = self.docs.get_mut(uri) {
                                doc.text = text.to_string();
                            }
                        }
                        self.analyze_and_publish(uri, writer);
                    }
                }
                "textDocument/didClose" => {
                    if let Some(uri) = params
                        .get("textDocument")
                        .and_then(|t| t.get("uri"))
                        .and_then(|u| u.as_str())
                    {
                        self.docs.remove(uri);
                        self.analysis.remove(uri);
                        let notif = json!({
                            "jsonrpc": "2.0",
                            "method": "textDocument/publishDiagnostics",
                            "params": { "uri": uri, "diagnostics": [] }
                        });
                        let _ = write_lsp_message(writer, &notif);
                    }
                }
                "textDocument/hover" => {
                    let result = self.handle_hover(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/definition" => {
                    let result = self.handle_definition(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/completion" => {
                    let result = self.handle_completion(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/documentSymbol" => {
                    let result = self.handle_document_symbol(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/formatting" => {
                    let result = self.handle_formatting(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/inlayHint" => {
                    let result = self.handle_inlay_hint(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/codeAction" => {
                    let result = self.handle_code_action(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/references" => {
                    let result = self.handle_references(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/rename" => {
                    let result = self.handle_rename(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/implementation" => {
                    let result = self.handle_implementation(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/prepareCallHierarchy" => {
                    let result = self.handle_prepare_call_hierarchy(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "callHierarchy/incomingCalls" => {
                    let result = self.handle_call_hierarchy_incoming(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "callHierarchy/outgoingCalls" => {
                    let result = self.handle_call_hierarchy_outgoing(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/semanticTokens/full" => {
                    let result = self.handle_semantic_tokens(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/signatureHelp" => {
                    let result = self.handle_signature_help(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "workspace/symbol" => {
                    let result = self.handle_workspace_symbol(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/codeLens" => {
                    let result = self.handle_code_lens(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/documentHighlight" => {
                    let result = self.handle_document_highlight(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "textDocument/foldingRange" => {
                    let result = self.handle_folding_range(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                "taut/expandMacro" => {
                    let result = self.handle_expand_macro(&params);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id.unwrap_or(Value::Null),
                        "result": result
                    });
                    if write_lsp_message(writer, &resp).is_err() {
                        return false;
                    }
                }
                _ => {
                    // Respond with null/method-not-found for unknown requests that expect a response
                    if let Some(req_id) = id {
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": Value::Null
                        });
                        if write_lsp_message(writer, &resp).is_err() {
                            return false;
                        }
                    }
                }
            }
        }
    }

    fn overlays(&self) -> BTreeMap<PathBuf, String> {
        let mut out = BTreeMap::new();
        for doc in self.docs.values() {
            if let Some(p) = &doc.path {
                out.insert(p.clone(), doc.text.clone());
            }
        }
        out
    }

    fn analyze_and_publish<W: Write>(&mut self, uri: &str, writer: &mut W) {
        let Some(doc) = self.docs.get(uri).cloned() else {
            return;
        };

        let mut analyzed = AnalyzedDoc {
            raw_program: None,
            full_program: None,
            active_file_id: 0,
            report: None,
            verify_ms: 0,
            parse_error: None,
        };

        // 1. Always parse raw active buffer first for immediate syntax diagnostics & outline.
        match parse_with_file_id(&doc.text, 0) {
            Ok(raw) => {
                analyzed.raw_program = Some(raw);
            }
            Err(pe) => {
                analyzed.parse_error = Some((pe.span.line, pe.span.col, pe.message));
            }
        }

        // 2. If raw parse succeeded, attempt full package load (with unsaved overlays) + verification.
        if analyzed.parse_error.is_none() {
            let overlays = self.overlays();
            let loaded = if let Some(path) = &doc.path {
                if path.exists() || path.parent().is_some_and(|p| p.exists()) {
                    let mode = if taut_syntax::is_test_source_file(path) {
                        LoadMode::Test
                    } else {
                        LoadMode::Production
                    };
                    load_package_with_overlays(path, mode, &BTreeMap::new(), &overlays)
                } else {
                    Err("virtual".into())
                }
            } else {
                Err("untitled".into())
            };

            match loaded {
                Ok(full) => {
                    let active_fid = doc
                        .path
                        .as_ref()
                        .and_then(|p| {
                            let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
                            let canon_str = canon.to_string_lossy();
                            full.source_files
                                .iter()
                                .position(|sf| sf == canon_str.as_ref())
                                .map(|idx| idx as u32)
                        })
                        .unwrap_or(0);
                    let t0 = std::time::Instant::now();
                    let rep = self.db.check_program_incremental(uri, &full);
                    analyzed.verify_ms = t0.elapsed().as_millis() as u64;
                    analyzed.active_file_id = active_fid;
                    analyzed.full_program = Some(full);
                    analyzed.report = Some(rep);
                }
                Err(load_err) => {
                    // Fallback: run single-file expansion + check on raw_program
                    if let Some(mut single) = analyzed.raw_program.clone() {
                        let _ = taut_syntax::virtual_std::resolve_virtual_std_imports(&mut single);
                        taut_syntax::eval_cfg_attrs(&mut single);
                        if let Err(e) = taut_syntax::expand_comptime_and_macros(&mut single) {
                            analyzed.parse_error = Some((1, 1, e));
                        } else {
                            taut_syntax::expand_derives(&mut single);
                            let t0 = std::time::Instant::now();
                            let rep = self.db.check_program_incremental(uri, &single);
                            analyzed.verify_ms = t0.elapsed().as_millis() as u64;
                            analyzed.active_file_id = 0;
                            analyzed.full_program = Some(single);
                            analyzed.report = Some(rep);
                        }
                    } else if load_err != "virtual" && load_err != "untitled" {
                        analyzed.parse_error = Some((1, 1, load_err));
                    }
                }
            }
        }

        // 3. Build LSP Diagnostic[] payload for this document
        let mut lsp_diags: Vec<Value> = Vec::new();
        if let Some((line, col, msg)) = &analyzed.parse_error {
            let l0 = line.saturating_sub(1);
            let c0 = col.saturating_sub(1);
            lsp_diags.push(json!({
                "range": {
                    "start": { "line": l0, "character": c0 },
                    "end": { "line": l0, "character": c0 + 1 }
                },
                "severity": 1,
                "code": "E0001",
                "source": "taut",
                "message": msg
            }));
        } else if let Some(rep) = &analyzed.report {
            for d in &rep.diagnostics {
                // Only attach diagnostics belonging to this file (or fallback file_id 0 when active_file_id == 0)
                if analyzed.active_file_id != 0 && d.span.file_id != 0 && d.span.file_id != analyzed.active_file_id {
                    continue;
                }
                let l0 = d.span.line.saturating_sub(1);
                let c0 = d.span.col.saturating_sub(1);
                let len = if d.span.end > d.span.start {
                    (d.span.end - d.span.start).min(80)
                } else {
                    1
                };
                let mut full_msg = d.message.clone();
                if d.span.file_id == analyzed.active_file_id
                    && (d.code.starts_with("V10")
                        || matches!(
                            d.code.as_str(),
                            "E0410" | "E0411" | "E0412" | "E0413" | "E0420" | "E0421" | "E0430" | "E0440" | "E0441" | "E0442" | "E0443"
                        ))
                {
                    if let Some(cond) = crate::extract_span_snippet(&doc.text, d.span) {
                        full_msg.push_str(&format!("\ncondition: {}", cond));
                    }
                }
                for note in &d.notes {
                    if note.starts_with("verdict:") {
                        full_msg.push_str(&format!("\n{}", note));
                    } else {
                        full_msg.push_str(&format!("\nnote: {}", note));
                    }
                }
                if !d.counterexample.is_empty() {
                    let ce: Vec<String> = d
                        .counterexample
                        .iter()
                        .map(|(k, v)| format!("{} = {}", k, v))
                        .collect();
                    full_msg.push_str(&format!("\nZ3 counterexample: {}", ce.join(", ")));
                }
                lsp_diags.push(json!({
                    "range": {
                        "start": { "line": l0, "character": c0 },
                        "end": { "line": l0, "character": c0 + len }
                    },
                    "severity": 1,
                    "code": d.code,
                    "source": "taut-verify",
                    "message": full_msg
                }));
            }
        }

        self.analysis.insert(uri.to_string(), analyzed);

        let notif = json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {
                "uri": uri,
                "diagnostics": lsp_diags
            }
        });
        let _ = write_lsp_message(writer, &notif);
    }

    fn handle_hover(&self, params: &Value) -> Value {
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
            if let Some(pref) = &tok.qual_prefix {
                // 1. Qualified package symbol (`math.add` -> `math__add`)
                let mangled = format!("{}__{}", pref, tok.word);
                if let Some(md) = format_item_hover(prog, &layout, report, &mangled) {
                    return json!({ "contents": { "kind": "markdown", "value": md } });
                }
                // 2. Receiver type member (`ctx.json_raw`, `conn.get`, `HttpResponse.text`)
                let recv_ty = infer_receiver_type(&doc.text, pref, prog);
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

    fn handle_definition(&self, params: &Value) -> Value {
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

        let found_span = if let Some(pref) = &tok.qual_prefix {
            let mangled = format!("{}__{}", pref, tok.word);
            let recv_ty = infer_receiver_type(&doc.text, pref, prog);
            find_top_level_item_span(prog, &mangled)
                .or_else(|| {
                    recv_ty
                        .as_deref()
                        .and_then(|rty| find_member_span(prog, rty, &tok.word))
                })
                .or_else(|| find_any_impl_method_span(prog, &tok.word))
                .or_else(|| find_top_level_item_span(prog, &tok.word))
        } else {
            // Unqualified symbol: only jump to top-level declarations (never unrelated impl methods)
            find_top_level_item_span(prog, &tok.word)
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

    fn handle_completion(&self, params: &Value) -> Value {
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

        // 2. Member / package completion after `.`
        if let Some(dot_idx) = line_prefix.rfind('.') {
            let before_dot = &line_prefix[..dot_idx];
            let receiver_ident: String = before_dot
                .chars()
                .rev()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect::<String>()
                .chars()
                .rev()
                .collect();

            if !receiver_ident.is_empty() {
                if let Some(prog) = prog {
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

                    // 2c. Infer local variable type from text (e.g. `ctx Context`, `let u = User { ... }`)
                    if let Some(var_ty) = guess_var_type_in_source(&doc.text, &receiver_ident) {
                        for it in &prog.items {
                            match it {
                                Item::Record(r) if r.name == var_ty => {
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
                                Item::Bitfield(b) if b.name == var_ty => {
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
                                Item::Union(u) if u.name == var_ty => {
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
                                Item::Impl(im) if im.target_ty.display_name() == var_ty => {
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
            "MutPtr", "Float16x8", "Float32x4", "Float64x4", "Int32x4", "Int64x4", "UInt8x16",
            "Tensor", "Matrix", "Tensor3D", "Tensor4D", "Shape",
        ] {
            if seen.insert(ty.into()) {
                items.push(json!({ "label": ty, "kind": 22, "detail": "built-in type" }));
            }
        }

        json!(items)
    }

    fn handle_document_symbol(&self, params: &Value) -> Value {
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

    fn handle_formatting(&self, params: &Value) -> Value {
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
        let formatted = crate::format_taut_source(&doc.text);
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

    fn handle_inlay_hint(&self, params: &Value) -> Value {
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
        let Some(rep) = analyzed.report.as_ref() else {
            return json!([]);
        };
        let mut hints: Vec<Value> = Vec::new();
        let lines: Vec<&str> = doc.text.lines().collect();

        // 1. Subtype-dependent `refine_cast[T](x)` resolved return type hints (`-> Range[2, 6]` vs `-> Result[Range[2, 4], Text]`)
        for (&byte_off, resolved_ty) in &rep.mir.refine_cast_types {
            let (l, _) = offset_to_line_col(&doc.text, byte_off);
            if let Some(line_str) = lines.get(l as usize) {
                let end_col = line_str.len() as u32;
                hints.push(json!({
                    "position": { "line": l, "character": end_col },
                    "label": format!(" -> {}", resolved_ty),
                    "kind": 1,
                    "paddingLeft": true,
                    "tooltip": format!("Subtype-dependent `refine_cast` statically resolved to `{}`", resolved_ty)
                }));
            }
        }

        // 2. Per-function static verification badges (`✓ L0/Z3`, `⚡ bounds`, `⚡ @mem.fip`, `⚡ no-ov`)
        if let Some(prog) = analyzed.raw_program.as_ref() {
            for item in &prog.items {
                if let Item::Fn(f) = item {
                    let fn_line = f.span.line.saturating_sub(1) as u32;
                    let fn_l0 = rep
                        .proofs
                        .iter()
                        .filter(|p| {
                            p.span.start >= f.span.start
                                && p.span.end <= f.span.end
                                && p.tier == ProofTier::L0Fast
                        })
                        .count();
                    let fn_l1 = rep
                        .proofs
                        .iter()
                        .filter(|p| {
                            p.span.start >= f.span.start
                                && p.span.end <= f.span.end
                                && p.tier == ProofTier::L1Smt
                        })
                        .count();
                    let fn_bounds = rep
                        .mir
                        .proved_safe_indices
                        .iter()
                        .filter(|&&off| off >= f.span.start && off <= f.span.end)
                        .count();
                    let fn_no_ov = rep
                        .mir
                        .proved_no_overflow
                        .iter()
                        .filter(|&&off| off >= f.span.start && off <= f.span.end)
                        .count();
                    let is_fip = rep.mir.fip_verified_fns.contains(&f.name);
                    if fn_l0 + fn_l1 + fn_bounds + fn_no_ov > 0 || is_fip {
                        let mut parts = Vec::new();
                        if fn_l0 + fn_l1 > 0 {
                            parts.push(format!("✓ {} L0 / {} Z3", fn_l0, fn_l1));
                        }
                        if fn_bounds > 0 {
                            parts.push(format!("⚡ {} bounds", fn_bounds));
                        }
                        if fn_no_ov > 0 {
                            parts.push(format!("⚡ {} nsw", fn_no_ov));
                        }
                        if is_fip {
                            parts.push("⚡ @mem.fip".into());
                        }
                        if let Some(line_str) = lines.get(fn_line as usize) {
                            hints.push(json!({
                                "position": { "line": fn_line, "character": line_str.len() as u32 },
                                "label": format!("  [{}]", parts.join(" · ")),
                                "kind": 2,
                                "paddingLeft": true
                            }));
                        }
                    }
                    // 3. LSP 2.0 Tensor/Matrix static shape & compact byte-size inlay hints!
                    //    e.g. `Tensor[1, 1, 2, 3, 4, DType = Float16]` -> ` // rank=5, numel=24, 48B Float16`
                    fn collect_tensor_hints(
                        blk: &Block,
                        lines: &[&str],
                        hints: &mut Vec<Value>,
                    ) {
                        for stmt in &blk.stmts {
                            if let Stmt::Let { ty: Some(t), span, .. } = stmt {
                                if let Some(summary) = format_tensor_shape_hint(t) {
                                    let ln = span.line.saturating_sub(1) as u32;
                                    if let Some(line_str) = lines.get(ln as usize) {
                                        hints.push(json!({
                                            "position": { "line": ln, "character": line_str.len() as u32 },
                                            "label": format!("  // {}", summary),
                                            "kind": 1,
                                            "paddingLeft": true,
                                            "tooltip": format!("Static dependent-shape tensor layout: {}", summary)
                                        }));
                                    }
                                }
                            }
                            if let Stmt::While { body, .. } | Stmt::For { body, .. } = stmt {
                                collect_tensor_hints(body, lines, hints);
                            }
                        }
                    }
                    collect_tensor_hints(&f.body, &lines, &mut hints);

                    // 4. Inferred local variable type inlay hints for untyped `let x = ...` / `var x = ...`
                    let mut locals: BTreeMap<String, String> = BTreeMap::new();
                    for p in &f.params {
                        locals.insert(p.name.clone(), p.ty.display_name());
                    }
                    let full_prog = analyzed.full_program.as_ref().unwrap_or(prog);
                    collect_inferred_let_hints(&f.body, full_prog, &mut locals, &lines, &mut hints);
                }
            }
        }
        json!(hints)
    }

    fn handle_document_highlight(&self, params: &Value) -> Value {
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

    fn handle_folding_range(&self, params: &Value) -> Value {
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

    fn handle_code_action(&self, params: &Value) -> Value {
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
        let Some(rep) = self.analysis.get(uri).and_then(|a| a.report.as_ref()) else {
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

    /// Returns `(uri, text)` across all open editor documents plus unopened `.taut` files under
    /// `self.workspace_roots` (deduplicated by canonical path, bounded to 256 files for snappy UX).
    fn workspace_documents(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for (doc_uri, open) in &self.docs {
            if let Some(p) = uri_to_path(doc_uri) {
                seen.insert(std::fs::canonicalize(&p).unwrap_or(p));
            }
            out.push((doc_uri.clone(), open.text.clone()));
        }
        if !self.workspace_roots.is_empty() {
            let mut files = Vec::new();
            for root in &self.workspace_roots {
                collect_workspace_tn_files(root, &mut files, 256);
            }
            for fpath in files {
                let canon = std::fs::canonicalize(&fpath).unwrap_or_else(|_| fpath.clone());
                if !seen.insert(canon) {
                    continue;
                }
                if let Ok(src) = std::fs::read_to_string(&fpath) {
                    out.push((path_to_uri(&fpath), src));
                }
            }
        }
        out
    }

    fn handle_references(&self, params: &Value) -> Value {
        let Some((uri, line, ch)) = extract_text_doc_pos(params) else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(&uri) else {
            return json!([]);
        };
        let Some(tok) = word_at_position(&doc.text, line, ch) else {
            return json!([]);
        };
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

    fn handle_rename(&self, params: &Value) -> Value {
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

    fn handle_implementation(&self, params: &Value) -> Value {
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

    fn make_call_hierarchy_item(uri: &str, name: &str, span: Span, detail: &str) -> Value {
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

    fn handle_prepare_call_hierarchy(&self, params: &Value) -> Value {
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

    fn handle_call_hierarchy_incoming(&self, params: &Value) -> Value {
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

    fn handle_call_hierarchy_outgoing(&self, params: &Value) -> Value {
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

    fn handle_signature_help(&self, params: &Value) -> Value {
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

    fn handle_workspace_symbol(&self, params: &Value) -> Value {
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

    fn handle_expand_macro(&self, params: &Value) -> Value {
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

    fn handle_code_lens(&self, params: &Value) -> Value {
        let Some(uri) = params.get("textDocument").and_then(|t| t.get("uri")).and_then(|u| u.as_str()) else {
            return Value::Array(Vec::new());
        };
        let Some(an) = self.analysis.get(uri) else {
            return Value::Array(Vec::new());
        };
        let Some(prog) = an.raw_program.as_ref() else {
            return Value::Array(Vec::new());
        };
        let file_path = self
            .docs
            .get(uri)
            .and_then(|d| d.path.as_ref())
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| uri.to_string());
        let mut lenses = Vec::new();
        for item in &prog.items {
            if let Item::Fn(f) = item {
                let ln = f.span.line.saturating_sub(1);
                let range = json!({
                    "start": { "line": ln, "character": 0 },
                    "end": { "line": ln, "character": 0 }
                });
                if f.is_test {
                    lenses.push(json!({
                        "range": range,
                        "command": {
                            "title": "▶ Run Test",
                            "command": "taut.runTest",
                            "arguments": [file_path, f.name]
                        }
                    }));
                }
                if f.name == "main" {
                    lenses.push(json!({
                        "range": range,
                        "command": {
                            "title": "🐞 Debug",
                            "command": "taut.debugFile",
                            "arguments": [file_path]
                        }
                    }));
                }
                if let Some(rep) = &an.report {
                    let fn_start = f.span.start;
                    let fn_end = f.body.span.end.max(f.span.end);
                    let has_cex = rep.diagnostics.iter().any(|d| {
                        d.span.file_id == an.active_file_id
                            && d.span.start >= fn_start
                            && d.span.start <= fn_end
                            && !d.counterexample.is_empty()
                    });
                    if has_cex {
                        lenses.push(json!({
                            "range": range,
                            "command": {
                                "title": "🧪 Emit @test Repro",
                                "command": "taut.emitRepro",
                                "arguments": [file_path, f.name]
                            }
                        }));
                    }
                    let mut l0_count = 0usize;
                    let mut l1_count = 0usize;
                    for p in &rep.proofs {
                        if p.span.file_id == an.active_file_id
                            && p.span.start >= fn_start
                            && p.span.start <= fn_end
                        {
                            match p.tier {
                                ProofTier::L0Fast => l0_count += 1,
                                ProofTier::L1Smt => l1_count += 1,
                            }
                        }
                    }
                    let proof_count = l0_count + l1_count;
                    let bounds_elided = rep
                        .mir
                        .proved_safe_indices
                        .iter()
                        .filter(|&&off| off >= fn_start && off <= fn_end)
                        .count();
                    let mut badges = Vec::new();
                    if proof_count > 0 {
                        badges.push(format!(
                            "✓ {} proof{} (L0:{}, L1:{})",
                            proof_count,
                            if proof_count == 1 { "" } else { "s" },
                            l0_count,
                            l1_count
                        ));
                    }
                    if bounds_elided > 0 {
                        badges.push(format!(
                            "⚡ {} bounds check{} elided",
                            bounds_elided,
                            if bounds_elided == 1 { "" } else { "s" }
                        ));
                    }
                    if f.attrs.iter().any(|a| a.name == "gpu.kernel") {
                        let has_barrier_err = rep.diagnostics.iter().any(|d| {
                            d.code == "E0842"
                                && d.span.start >= fn_start
                                && d.span.start <= fn_end
                        });
                        let has_barrier_proof = rep.proofs.iter().any(|p| {
                            p.span.start >= fn_start
                                && p.span.start <= fn_end
                                && p.obligation.contains("barrier-uniformity")
                        });
                        let write_error = rep.diagnostics.iter().find(|d| {
                            d.code == "E0843" && d.span.file_id == f.span.file_id
                                && (fn_start..=fn_end).contains(&d.span.start)
                        });
                        let write_proof = rep.proofs.iter().find(|p| {
                            p.span == f.span && p.obligation.starts_with("E0843 disjoint-write")
                        });
                        let barrier_lbl = if has_barrier_err {
                            "E0842 barrier-divergent"
                        } else if has_barrier_proof {
                            "E0842 barrier-uniform"
                        } else {
                            "E0842 barrier-unproved"
                        };
                        let write_lbl = if let Some(p) = write_proof {
                            &p.obligation
                        } else if write_error.is_some_and(|d| !d.message.contains("unproved")) {
                            "E0843 write-conflict"
                        } else {
                            "E0843 write-disjoint unproved"
                        };
                        badges.push(format!(
                            "⚡ @gpu.kernel: {} · {} (MSL + WGSL)",
                            barrier_lbl, write_lbl
                        ));
                    }
                    if let Some(plan) = rep.mir.gpu_graphs.iter().find(|g| g.fn_name == f.name) {
                        let fused_summary = if plan.fusions.is_empty() {
                            "0 fused".to_string()
                        } else {
                            let names: Vec<&str> = plan.fusions.iter().map(|fu| fu.fused_name.as_str()).collect();
                            format!("{} fused ({})", plan.fusions.len(), names.join(", "))
                        };
                        badges.push(format!(
                            "⚡ @gpu.graph: {} pass(es) · {} · {} barrier(s) · {} VRAM slot(s)",
                            plan.nodes.len(),
                            fused_summary,
                            plan.barriers,
                            plan.vram_slots_used
                        ));
                    }
                    if rep.mir.checkfree_verified_fns.contains(&f.name) {
                        badges.push("⚡ @verify.checkfree".into());
                    }
                    if rep.mir.fip_verified_fns.contains(&f.name) {
                        badges.push("♻ @mem.fip".into());
                    }
                    if rep.mir.arena_verified_fns.contains(&f.name) {
                        badges.push("⛁ @mem.arena".into());
                    }
                    if !badges.is_empty() {
                        badges.push(format!("⏱ {}ms", an.verify_ms));
                        lenses.push(json!({
                            "range": range,
                            "command": {
                                "title": badges.join(" · "),
                                "command": ""
                            }
                        }));
                    }
                }
            } else if let Item::Record(r) = item {
                if let Some(dattr) = r.attrs.iter().find(|a| a.name == "derive") {
                    let ln = r.span.line.saturating_sub(1);
                    let col = r.span.col.saturating_sub(1);
                    let traits: Vec<String> = dattr
                        .args
                        .iter()
                        .filter_map(|a| match &a.value.kind {
                            ExprKind::Ident(s) => Some(s.clone()),
                            _ => None,
                        })
                        .collect();
                    let impl_cnt = an
                        .full_program
                        .as_ref()
                        .map(|fp| {
                            fp.items
                                .iter()
                                .filter(|it| match it {
                                    Item::Impl(im) => {
                                        let td = im.target_ty.display_name();
                                        td.split('[').next().unwrap_or(&td) == r.name
                                    }
                                    _ => false,
                                })
                                .count()
                        })
                        .unwrap_or(0);
                    lenses.push(json!({
                        "range": {
                            "start": { "line": ln, "character": 0 },
                            "end": { "line": ln, "character": 0 }
                        },
                        "command": {
                            "title": format!("⚙ Expand @derive({}) ({} impl{})", traits.join(", "), impl_cnt, if impl_cnt == 1 { "" } else { "s" }),
                            "command": "taut.expandMacro",
                            "arguments": [uri, ln, col]
                        }
                    }));
                }
            } else if let Item::Enum(e) = item {
                if let Some(dattr) = e.attrs.iter().find(|a| a.name == "derive") {
                    let ln = e.span.line.saturating_sub(1);
                    let col = e.span.col.saturating_sub(1);
                    let traits: Vec<String> = dattr
                        .args
                        .iter()
                        .filter_map(|a| match &a.value.kind {
                            ExprKind::Ident(s) => Some(s.clone()),
                            _ => None,
                        })
                        .collect();
                    let impl_cnt = an
                        .full_program
                        .as_ref()
                        .map(|fp| {
                            fp.items
                                .iter()
                                .filter(|it| match it {
                                    Item::Impl(im) => {
                                        let td = im.target_ty.display_name();
                                        td.split('[').next().unwrap_or(&td) == e.name
                                    }
                                    _ => false,
                                })
                                .count()
                        })
                        .unwrap_or(0);
                    lenses.push(json!({
                        "range": {
                            "start": { "line": ln, "character": 0 },
                            "end": { "line": ln, "character": 0 }
                        },
                        "command": {
                            "title": format!("⚙ Expand @derive({}) ({} impl{})", traits.join(", "), impl_cnt, if impl_cnt == 1 { "" } else { "s" }),
                            "command": "taut.expandMacro",
                            "arguments": [uri, ln, col]
                        }
                    }));
                }
            } else if let Item::MacroCall { name, span, .. } = item {
                let ln = span.line.saturating_sub(1);
                let col = span.col.saturating_sub(1);
                lenses.push(json!({
                    "range": {
                        "start": { "line": ln, "character": 0 },
                        "end": { "line": ln, "character": 0 }
                    },
                    "command": {
                        "title": format!("⚙ Expand {}!()", name),
                        "command": "taut.expandMacro",
                        "arguments": [uri, ln, col]
                    }
                }));
            }
        }
        Value::Array(lenses)
    }

    fn handle_semantic_tokens(&self, params: &Value) -> Value {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(|u| u.as_str())
        else {
            return json!({ "data": [] });
        };
        let Some(doc) = self.docs.get(uri) else {
            return json!({ "data": [] });
        };
        // Token types: 0=keyword, 1=type, 2=function, 3=variable, 4=number, 5=string, 6=operator, 7=macro
        // Modifiers: bit 0=declaration, bit 1=readonly, bit 2=ghost
        let mut data: Vec<u32> = Vec::new();
        let mut prev_line: u32 = 0;
        let mut prev_col: u32 = 0;
        for (l_idx, line) in doc.text.lines().enumerate() {
            let bytes = line.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    break;
                }
                if bytes[i] == b'"' {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'"' {
                        if bytes[i] == b'\\' {
                            i += 1;
                        }
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                    push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, (i - start) as u32, 5, 0);
                    continue;
                }
                if bytes[i].is_ascii_digit() {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.') {
                        i += 1;
                    }
                    push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, (i - start) as u32, 4, 0);
                    continue;
                }
                if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let word = &line[start..i];
                    let is_macro = i < bytes.len() && bytes[i] == b'!';
                    if is_macro {
                        i += 1;
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, (i - start) as u32, 7, 0);
                    } else if matches!(
                        word,
                        "pub" | "fn" | "pure" | "async" | "await" | "unsafe" | "comptime" | "macro"
                            | "quote" | "attr" | "record" | "enum" | "interface" | "impl" | "type"
                            | "const" | "extern" | "bitfield" | "union" | "test" | "let" | "var"
                            | "if" | "else" | "match" | "while" | "for" | "in" | "return" | "break"
                            | "continue" | "defer" | "assert" | "mutate" | "import" | "as" | "where"
                            | "requires" | "ensures" | "invariant" | "decreases" | "old" | "forall"
                            | "exists" | "inout" | "dyn" | "true" | "false"
                    ) {
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, word.len() as u32, 0, 0);
                    } else if matches!(word, "ghost" | "lemma") {
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, word.len() as u32, 0, 4);
                    } else if word.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, word.len() as u32, 1, 0);
                    } else if i < bytes.len() && (bytes[i] == b'(' || bytes[i] == b'[') {
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, word.len() as u32, 2, 0);
                    }
                    continue;
                }
                i += 1;
            }
        }
        json!({ "data": data })
    }
}

fn offset_to_line_col(text: &str, byte_off: usize) -> (u32, u32) {
    let clamped = byte_off.min(text.len());
    let prefix = &text[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() as u32;
    let col = prefix.rsplit('\n').next().map(|s| s.len()).unwrap_or(0) as u32;
    (line, col)
}

fn find_word_occurrences(text: &str, word: &str) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    if word.is_empty() {
        return out;
    }
    for (l_idx, line) in text.lines().enumerate() {
        let bytes = line.as_bytes();
        let wlen = word.len();
        let mut i = 0usize;
        while i + wlen <= bytes.len() {
            if &line[i..i + wlen] == word {
                let left_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let right_ok = i + wlen == bytes.len()
                    || !(bytes[i + wlen].is_ascii_alphanumeric() || bytes[i + wlen] == b'_');
                if left_ok && right_ok {
                    out.push((l_idx as u32, i as u32, (i + wlen) as u32));
                    i += wlen;
                    continue;
                }
            }
            i += 1;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn push_sem_tok(
    data: &mut Vec<u32>,
    prev_line: &mut u32,
    prev_col: &mut u32,
    line: u32,
    col: u32,
    len: u32,
    ty: u32,
    mods: u32,
) {
    let dl = line - *prev_line;
    let dc = if dl == 0 { col.saturating_sub(*prev_col) } else { col };
    data.extend_from_slice(&[dl, dc, len, ty, mods]);
    *prev_line = line;
    *prev_col = col;
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 Content-Length framing
// ---------------------------------------------------------------------------

fn read_lsp_message<R: BufRead>(reader: &mut R) -> io::Result<Option<Value>> {
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            if let Ok(len) = rest.trim().parse::<usize>() {
                content_length = Some(len);
            }
        }
    }
    let Some(len) = content_length else {
        return Ok(None);
    };
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    let val: Value = serde_json::from_slice(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(val))
}

fn write_lsp_message<W: Write>(writer: &mut W, msg: &Value) -> io::Result<()> {
    let body = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write!(writer, "Content-Length: {}\r\n\r\n", body.len())?;
    writer.write_all(&body)?;
    writer.flush()
}

// ---------------------------------------------------------------------------
// Helpers: URI, cursor text extraction, hover formatting, symbol lookup
// ---------------------------------------------------------------------------

fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let raw = uri.strip_prefix("file://")?;
    let mut bytes = Vec::with_capacity(raw.len());
    let src = raw.as_bytes();
    let mut i = 0;
    while i < src.len() {
        if src[i] == b'%' && i + 2 < src.len() {
            if let Ok(hex) = std::str::from_utf8(&src[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    bytes.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        bytes.push(src[i]);
        i += 1;
    }
    let s = String::from_utf8(bytes).ok()?;
    Some(PathBuf::from(s))
}

fn collect_workspace_tn_files(dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if out.len() >= limit {
            break;
        }
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(
                name,
                ".git" | "target" | "node_modules" | ".taut-cache" | ".taut" | "dist" | "build"
            ) {
                continue;
            }
            collect_workspace_tn_files(&path, out, limit);
        } else if path.extension().and_then(|e| e.to_str()) == Some("taut") {
            out.push(path);
        }
    }
}

fn format_expanded_impl(im: &taut_syntax::ImplDecl) -> String {
    let mut out = String::new();
    out.push_str("impl ");
    if !im.type_params.is_empty() {
        out.push('[');
        out.push_str(&im.type_params.join(", "));
        out.push_str("] ");
    }
    out.push_str(&im.target_ty.display_name());
    if let Some(iface) = &im.interface {
        out.push_str(" : ");
        out.push_str(&iface.display_name());
    }
    out.push_str(" {\n");
    for m in &im.methods {
        out.push_str("    ");
        out.push_str(&format_fn_sig(m));
        out.push_str(" { ... }\n");
    }
    out.push('}');
    out
}

fn path_to_uri(path: &Path) -> String {
    let s = path.to_string_lossy();
    let encoded = s.replace(' ', "%20");
    if encoded.starts_with('/') {
        format!("file://{}", encoded)
    } else {
        format!("file:///{}", encoded)
    }
}

fn span_file_uri(prog: &Program, span: Span, fallback_uri: &str) -> String {
    if span.file_id == 0 {
        return fallback_uri.to_string();
    }
    if let Some(p) = prog.source_files.get(span.file_id as usize) {
        if !p.starts_with('<') {
            return path_to_uri(Path::new(p));
        }
    }
    fallback_uri.to_string()
}

fn extract_text_doc_pos(params: &Value) -> Option<(String, usize, usize)> {
    let uri = params
        .get("textDocument")?
        .get("uri")?
        .as_str()?
        .to_string();
    let pos = params.get("position")?;
    let line = pos.get("line")?.as_u64()? as usize;
    let ch = pos.get("character")?.as_u64()? as usize;
    Some((uri, line, ch))
}

fn line_prefix_before_cursor(text: &str, line: usize, ch: usize) -> String {
    let Some(ln) = text.lines().nth(line) else {
        return String::new();
    };
    ln.chars().take(ch).collect()
}

#[derive(Debug, Clone)]
struct CursorToken {
    word: String,
    qual_prefix: Option<String>,
    is_attr: bool,
    is_string_lit: bool,
}

fn word_at_position(text: &str, line: usize, ch: usize) -> Option<CursorToken> {
    let ln = text.lines().nth(line)?;
    let chars: Vec<char> = ln.chars().collect();
    if chars.is_empty() {
        return None;
    }
    let idx = ch.min(chars.len().saturating_sub(1));
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let pivot = if is_ident(chars[idx]) {
        idx
    } else if idx > 0 && is_ident(chars[idx - 1]) {
        idx - 1
    } else {
        return None;
    };
    let mut start = pivot;
    while start > 0 && is_ident(chars[start - 1]) {
        start -= 1;
    }
    let mut end = pivot + 1;
    while end < chars.len() && is_ident(chars[end]) {
        end += 1;
    }
    let word: String = chars[start..end].iter().collect();

    // Check whether cursor is inside a string literal on this line
    let mut in_str = false;
    let mut i = 0;
    while i < start {
        if chars[i] == '\\' && in_str {
            i += 2;
            continue;
        }
        if chars[i] == '"' {
            in_str = !in_str;
        }
        i += 1;
    }

    // Recognize dotted attributes `@domain.name` regardless of which segment the cursor sits on.
    let mut attr_start = start;
    while attr_start >= 2 && chars[attr_start - 1] == '.' && is_ident(chars[attr_start - 2]) {
        attr_start -= 1;
        while attr_start > 0 && is_ident(chars[attr_start - 1]) {
            attr_start -= 1;
        }
    }
    let is_attr = !in_str && attr_start > 0 && chars[attr_start - 1] == '@';
    let (word, qual_prefix) = if is_attr {
        let mut attr_end = end;
        while attr_end + 1 < chars.len() && chars[attr_end] == '.' && is_ident(chars[attr_end + 1]) {
            attr_end += 1;
            while attr_end < chars.len() && is_ident(chars[attr_end]) {
                attr_end += 1;
            }
        }
        (chars[attr_start..attr_end].iter().collect(), None)
    } else {
        let qual_prefix = if !in_str && start >= 2 && chars[start - 1] == '.' {
            let mut pstart = start - 1;
            while pstart > 0 && is_ident(chars[pstart - 1]) {
                pstart -= 1;
            }
            if pstart < start - 1 {
                Some(chars[pstart..start - 1].iter().collect())
            } else {
                None
            }
        } else {
            None
        };
        (word, qual_prefix)
    };
    Some(CursorToken {
        word,
        qual_prefix,
        is_attr,
        is_string_lit: in_str,
    })
}

fn make_doc_symbol(name: &str, kind: u32, span: Span, detail: String, children: Vec<Value>) -> Value {
    let l0 = span.line.saturating_sub(1);
    let c0 = span.col.saturating_sub(1);
    let range = json!({
        "start": { "line": l0, "character": c0 },
        "end": { "line": l0, "character": c0 + name.len().max(1) }
    });
    json!({
        "name": name,
        "detail": detail,
        "kind": kind,
        "range": range,
        "selectionRange": range,
        "children": children
    })
}

fn compute_import_insert_pos(lines: &[&str], imp: &str) -> (usize, String) {
    let mut last_import: Option<usize> = None;
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim_start();
        if t.starts_with("import ") || t.starts_with("pub import ") {
            last_import = Some(idx);
        }
    }
    if let Some(idx) = last_import {
        return (idx + 1, format!("{}\n", imp));
    }
    let mut idx = 0usize;
    while idx < lines.len() {
        let t = lines[idx].trim();
        if t.starts_with("//") || t.is_empty() {
            idx += 1;
        } else {
            break;
        }
    }
    (idx, format!("{}\n\n", imp))
}

fn find_attr_in_slice<'a>(
    attrs: &'a [Attr],
    active_fid: u32,
    line0: usize,
    ch0: usize,
) -> Option<&'a Attr> {
    let target_line = line0 + 1;
    for a in attrs {
        if a.span.file_id == active_fid && a.span.line == target_line {
            let start = a.span.col.saturating_sub(1);
            let end = start + a.display_name().len() + 2;
            if ch0 >= start && ch0 <= end {
                return Some(a);
            }
        }
    }
    None
}

fn find_attr_at_position<'a>(
    prog: &'a Program,
    active_fid: u32,
    line0: usize,
    ch0: usize,
) -> Option<&'a Attr> {
    for item in &prog.items {
        let found = match item {
            Item::Fn(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::ExternFn(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::TypeAlias(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Record(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0).or_else(|| {
                d.fields
                    .iter()
                    .find_map(|f| find_attr_in_slice(&f.attrs, active_fid, line0, ch0))
            }),
            Item::Enum(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Union(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Bitfield(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Interface(d) => {
                find_attr_in_slice(&d.attrs, active_fid, line0, ch0).or_else(|| {
                    d.methods
                        .iter()
                        .find_map(|m| find_attr_in_slice(&m.attrs, active_fid, line0, ch0))
                })
            }
            Item::Impl(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0).or_else(|| {
                d.methods
                    .iter()
                    .find_map(|m| find_attr_in_slice(&m.attrs, active_fid, line0, ch0))
            }),
            Item::Const(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Macro(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::AttrDecl(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            _ => None,
        };
        if found.is_some() {
            return found;
        }
    }
    None
}

fn find_attr_decl<'a>(prog: &'a Program, name: &str) -> Option<&'a AttrDecl> {
    // 1. Exact canonical or direct name match
    for item in &prog.items {
        if let Item::AttrDecl(a) = item {
            if a.name == name || a.canonical() == name {
                return Some(a);
            }
        }
    }
    // 2. Module-qualified shorthand match (e.g. `@web.get` -> `std.web.app.get`, `@lock.lattice` -> `std.lock.lock.lattice`)
    if let Some((ns, member)) = name.rsplit_once('.') {
        let suffix = format!(".{}", member);
        let ns_seg = format!(".{}.", ns);
        let ns_prefix = format!("{}.", ns);
        let mut fallback: Option<&'a AttrDecl> = None;
        for item in &prog.items {
            if let Item::AttrDecl(a) = item {
                let canon = a.canonical();
                if canon.ends_with(&suffix) {
                    if canon.contains(&ns_seg) || canon.starts_with(&ns_prefix) {
                        return Some(a);
                    }
                    if fallback.is_none() {
                        fallback = Some(a);
                    }
                }
            }
        }
        if fallback.is_some() {
            return fallback;
        }
    }
    // 3. Bare short name match (e.g. `import std.web.app.{get}` -> `@get`)
    let bare_suffix = format!(".{}", name);
    for item in &prog.items {
        if let Item::AttrDecl(a) = item {
            if a.canonical().ends_with(&bare_suffix) {
                return Some(a);
            }
        }
    }
    None
}

fn find_top_level_item_span(prog: &Program, name: &str) -> Option<Span> {
    for item in prog.items.iter().chain(prog.comptime_items.iter()) {
        match item {
            Item::Fn(f) if f.name == name => return Some(f.span),
            Item::ExternFn(f) if f.name == name => return Some(f.span),
            Item::Record(r) if r.name == name => return Some(r.span),
            Item::Union(u) if u.name == name => return Some(u.span),
            Item::Bitfield(b) if b.name == name => return Some(b.span),
            Item::Enum(e) if e.name == name => return Some(e.span),
            Item::Interface(i) if i.name == name => return Some(i.span),
            Item::TypeAlias(t) if t.name == name => return Some(t.span),
            Item::Const(c) if c.name == name => return Some(c.span),
            Item::Macro(m) if m.name == name => return Some(m.span),
            Item::AttrDecl(a) if a.name == name => return Some(a.span),
            _ => {}
        }
    }
    None
}

fn type_head_base(display: &str) -> &str {
    display.split('[').next().unwrap_or(display).trim()
}

fn find_member_span(prog: &Program, receiver_ty: &str, member: &str) -> Option<Span> {
    let base = type_head_base(receiver_ty);
    for item in &prog.items {
        match item {
            Item::Impl(im) if type_head_base(&im.target_ty.display_name()) == base => {
                for m in &im.methods {
                    if m.name == member {
                        return Some(m.span);
                    }
                }
            }
            Item::Record(r) if r.name == base => {
                for f in &r.fields {
                    if f.name == member {
                        return Some(f.span);
                    }
                }
            }
            Item::Union(u) if u.name == base => {
                for f in &u.fields {
                    if f.name == member {
                        return Some(f.span);
                    }
                }
            }
            Item::Bitfield(b) if b.name == base => {
                for f in &b.fields {
                    if f.name == member {
                        return Some(f.span);
                    }
                }
            }
            Item::Enum(e) if e.name == base => {
                for v in &e.variants {
                    if v.name == member {
                        return Some(v.span);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn find_any_impl_method_span(prog: &Program, member: &str) -> Option<Span> {
    for item in &prog.items {
        if let Item::Impl(im) = item {
            for m in &im.methods {
                if m.name == member {
                    return Some(m.span);
                }
            }
        }
    }
    None
}

fn format_member_hover(
    prog: &Program,
    receiver_ty: &str,
    member: &str,
    report: Option<&CheckReport>,
) -> Option<String> {
    let base = type_head_base(receiver_ty);
    for item in &prog.items {
        match item {
            Item::Impl(im) if type_head_base(&im.target_ty.display_name()) == base => {
                for m in &im.methods {
                    if m.name == member {
                        return Some(format_fn_hover(m, Some(&im.target_ty.display_name()), report));
                    }
                }
            }
            Item::Record(r) if r.name == base => {
                for f in &r.fields {
                    if f.name == member {
                        let pred = f
                            .predicate
                            .as_ref()
                            .map(|w| format!(" where {}", expr_brief(w)))
                            .unwrap_or_default();
                        return Some(format!(
                            "```taut\n{}.{} {}{}\n```\n\nField of record `{}`.",
                            r.name,
                            f.name,
                            f.ty.display_name(),
                            pred,
                            r.name
                        ));
                    }
                }
            }
            Item::Bitfield(b) if b.name == base => {
                for f in &b.fields {
                    if f.name == member {
                        return Some(format!(
                            "```taut\n{}.{}: {} bits\n```\n\nField of bitfield `{}` (`{}`).",
                            b.name,
                            f.name,
                            f.bits,
                            b.name,
                            b.backing_ty.display_name()
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn attribute_hover(name: &str) -> Option<String> {
    let desc = match name {
        "web.get" => "```taut\n@web.get(\"/path\")\n```\n\nHTTP `GET` route handler attribute (`import std.web.app as web`). Discovered at compile time by `fns_with_attr(attr_id(get))` and `mount_annotated_routes!()` with zero runtime reflection.",
        "web.post" => "```taut\n@web.post(\"/path\")\n```\n\nHTTP `POST` route handler attribute (`import std.web.app as web`). Discovered at compile time by `fns_with_attr(attr_id(post))` and `mount_annotated_routes!()`.",
        "web.put" => "```taut\n@web.put(\"/path\")\n```\n\nHTTP `PUT` route handler attribute (`import std.web.app as web`). Discovered at compile time by `fns_with_attr(attr_id(put))` and `mount_annotated_routes!()`.",
        "web.delete" => "```taut\n@web.delete(\"/path\")\n```\n\nHTTP `DELETE` route handler attribute (`import std.web.app as web`). Discovered at compile time by `fns_with_attr(attr_id(delete))` and `mount_annotated_routes!()`.",
        "ffi.repr" => "```taut\n@ffi.repr(C)\n```\n\nC-ABI compatible record memory layout for FFI and deterministic byte offsets (`size_of`, `align_of`, `offset_of`).",
        "ffi.packed" => "```taut\n@ffi.packed\n```\n\nUnaligned packed struct layout (`align = 1`, zero inter-field padding).",
        "ffi.align" => "```taut\n@ffi.align(N)\n```\n\nExplicit minimum power-of-two byte alignment for a record or union.",
        "ffi.export" => "```taut\n@ffi.export\n```\n\nExport function with C ABI symbol name for `--lib static|shared` and `--emit-header`.",
        "ffi.link" => "```taut\n@ffi.link(\"libname\")\n```\n\nLink an external C/native library for `extern \"C\"` declarations.",
        "cfg" => "```taut\n@cfg(os = \"macos\")\n```\n\nCompile-time conditional compilation predicate (`os`, `arch`, `family`, `target_pointer_width`, `not(...)`).",
        "derive" => "```taut\n@derive(Eq, Hash, ToJson, FromJson, JsonSchema)\n```\n\nCompile-time interface derivation with automatic refinement-preserving validation.",
        "evolve.schema" => "```taut\n@evolve.schema(\"namespace.Entity\")\n```\n\nMarks a record for versioned schema evolution and SMT compatibility verification (`taut evolve check`).",
        "evolve.field" => "```taut\n@evolve.field(N)\n```\n\nOptional explicit stable wire/storage field ID for `@evolve.schema` records.",
        "evolve.migration" => "```taut\n@evolve.migration(entity = \"T\", from = \"v1\", to = \"v2\", down = fn_name)\n```\n\nRegisters pure-function schema evolution verified by `taut evolve check`.",
        "mem.no_heap" => "```taut\n@mem.no_heap\n```\n\nCompile-time contract guaranteeing the function performs zero heap allocations (`E0701`).",
        "mem.fip" => "```taut\n@mem.fip\n```\n\nFunctional-In-Place reuse contract guaranteeing zero fresh heap allocation (`E0702`).",
        "mem.arena" => "```taut\n@mem.arena\n```\n\nScoped bump-arena memory management for the function.",
        "gpu.kernel" => "```taut\n@gpu.kernel\n```\n\nSingle-source GPU compute kernel lowered to Metal, CUDA, WGSL, and SPIR-V.",
        "gpu.graph" => "```taut\n@gpu.graph\n```\n\nFused GPU kernel pipeline graph.",
        "verify.model_check" => "```taut\n@verify.model_check(name = \"...\", init = ..., events = ..., invariants = [...])\n```\n\nExhaustive Shared-MIR state-machine model check (also exportable to TLA+).",
        "verify.lemma" => "```taut\n@verify.lemma\n```\n\nZero-overhead proof lemma whose `ensures` facts are injected into callers.",
        "verify.checkfree" => "```taut\n@verify.checkfree\n```\n\nRequires all array/slice bounds checks to be proved away statically (`E0704`).",
        "verify.strict_match" => "```taut\n@verify.strict_match\n```\n\nEnforces explicit pattern coverage without top-level wildcard `_` fallback (`E0302`).",
        "lock.lattice" => "```taut\n@lock.lattice\n```\n\nDeclares an enum whose variant order defines a deadlock-free lock acquisition lattice.",
        "lock.acquires" => "```taut\n@lock.acquires(LockA, LockB)\n```\n\nDeclares the sequence of locks acquired by a function, verified against `@lock.lattice`.",
        "test" => "```taut\n@test\nfn my_test() { ... }\n```\n\nMarks a test function discovered and executed by `taut test`.",
        "ghost" => "```taut\n@ghost\n```\n\nMarks a proof-only field or function that is statically verified and erased before codegen.",
        "bitfield" => "```taut\n@bitfield(UInt16)\npub record Flags { @bits(1) syn UInt16 }\n```\n\nDeclares a bit-packed record backed by an unsigned integer type.",
        "must_use" => "```taut\n@must_use\n```\n\nRequires callers to consume or explicitly `discard` the return value (`E0215`).",
        _ => return None,
    };
    Some(desc.to_string())
}

fn infer_receiver_type(src: &str, receiver: &str, prog: &Program) -> Option<String> {
    // 1. Direct type name (e.g. `HttpResponse.text`, `Option.Some`)
    if receiver.chars().next().is_some_and(|c| c.is_uppercase()) {
        return Some(receiver.to_string());
    }
    // 2. Direct parameter / literal annotation from source text
    if let Some(ty) = guess_var_type_in_source(src, receiver) {
        return Some(ty);
    }
    // 3. Infer from function call initializer: `let app = build_app()` or `var conn = match http_connect(...) { ... }`
    for line in src.lines() {
        for pat in [
            format!("let {} = ", receiver),
            format!("var {} = ", receiver),
        ] {
            if let Some(idx) = line.find(&pat) {
                let mut rest = line[idx + pat.len()..].trim();
                let is_match = if let Some(after) = rest.strip_prefix("match ") {
                    rest = after.trim();
                    true
                } else {
                    false
                };
                let callee: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !callee.is_empty() {
                    for it in &prog.items {
                        if let Item::Fn(f) = it {
                            if f.name == callee {
                                if let Some(rt) = &f.ret_ty {
                                    if is_match {
                                        if let taut_syntax::TypeExpr::Named { name, args, .. } = rt {
                                            if (name == "Result" || name == "Option") && !args.is_empty() {
                                                return Some(args[0].display_name());
                                            }
                                        }
                                    }
                                    return Some(rt.display_name());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn is_item_pub(item: &Item) -> bool {
    match item {
        Item::Fn(d) => d.is_pub,
        Item::Record(d) => d.is_pub,
        Item::Union(d) => d.is_pub,
        Item::Bitfield(d) => d.is_pub,
        Item::Enum(d) => d.is_pub,
        Item::Interface(d) => d.is_pub,
        Item::TypeAlias(d) => d.is_pub,
        Item::Const(d) => d.is_pub,
        Item::Macro(d) => d.is_pub,
        Item::ExternFn(d) => d.is_pub,
        _ => false,
    }
}

fn item_completion_info(item: &Item) -> Option<(String, u32, String)> {
    match item {
        Item::Fn(f) => Some((f.name.clone(), 3, format_fn_sig(f))),
        Item::ExternFn(ef) => Some((ef.name.clone(), 3, format!("extern \"C\" fn {}", ef.name))),
        Item::Record(r) => Some((r.name.clone(), 22, format!("record {}", r.name))),
        Item::Union(u) => Some((u.name.clone(), 22, format!("union {}", u.name))),
        Item::Bitfield(b) => Some((
            b.name.clone(),
            22,
            format!("@bitfield({}) record {}", b.backing_ty.display_name(), b.name),
        )),
        Item::Enum(e) => Some((e.name.clone(), 13, format!("enum {}", e.name))),
        Item::Interface(i) => Some((i.name.clone(), 8, format!("interface {}", i.name))),
        Item::TypeAlias(t) => Some((t.name.clone(), 22, format!("type {}", t.name))),
        Item::Const(c) => Some((c.name.clone(), 21, format!("const {}", c.name))),
        Item::Macro(m) => Some((format!("{}!", m.name), 15, format!("macro {}", m.name))),
        _ => None,
    }
}

fn format_attrs(attrs: &[Attr]) -> String {
    attrs
        .iter()
        .map(|a| {
            let disp = a.display_name();
            if a.args.is_empty() {
                format!("@{}", disp)
            } else {
                let args: Vec<String> = a
                    .args
                    .iter()
                    .map(|arg| {
                        let v = expr_brief(&arg.value);
                        if let Some(k) = &arg.key {
                            format!("{} = {}", k, v)
                        } else {
                            v
                        }
                    })
                    .collect();
                format!("@{}({})", disp, args.join(", "))
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn format_fn_sig(f: &FnDecl) -> String {
    let mut s = String::new();
    if f.is_pub {
        s.push_str("pub ");
    }
    if f.is_comptime {
        s.push_str("comptime ");
    }
    if f.is_test {
        s.push_str("test ");
    }
    if f.is_unsafe {
        s.push_str("unsafe ");
    }
    if f.is_async {
        s.push_str("async ");
    }
    if f.is_ghost {
        if !f.is_pure && f.ret_ty.is_none() {
            s.push_str("lemma ");
            s.push_str(&f.name);
        } else {
            s.push_str("ghost ");
            if f.is_pure {
                s.push_str("pure ");
            }
            s.push_str("fn ");
            s.push_str(&f.name);
        }
    } else {
        if f.is_pure {
            s.push_str("pure ");
        }
        s.push_str("fn ");
        s.push_str(&f.name);
    }
    if !f.type_params.is_empty() {
        s.push('[');
        s.push_str(&f.type_params.join(", "));
        s.push(']');
    }
    s.push('(');
    let ps: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let mut ps = String::new();
            if p.is_inout {
                ps.push_str("inout ");
            }
            ps.push_str(&p.name);
            if p.name != "self" {
                ps.push(' ');
                ps.push_str(&p.ty.display_name());
            }
            if let Some(w) = &p.predicate {
                ps.push_str(&format!(" where {}", expr_brief(w)));
            }
            ps
        })
        .collect();
    s.push_str(&ps.join(", "));
    s.push(')');
    if let Some(rt) = &f.ret_ty {
        s.push(' ');
        s.push_str(&rt.display_name());
    }
    s
}

fn format_iface_method_sig(m: &InterfaceMethodDecl) -> String {
    let mut s = String::new();
    if m.is_async {
        s.push_str("async ");
    }
    if m.is_pure {
        s.push_str("pure ");
    }
    s.push_str("fn ");
    s.push_str(&m.name);
    if !m.type_params.is_empty() {
        s.push('[');
        s.push_str(&m.type_params.join(", "));
        s.push(']');
    }
    s.push('(');
    let ps: Vec<String> = m
        .params
        .iter()
        .map(|p| {
            if p.name == "self" {
                if p.is_inout { "inout self".into() } else { "self".into() }
            } else {
                format!("{} {}", p.name, p.ty.display_name())
            }
        })
        .collect();
    s.push_str(&ps.join(", "));
    s.push(')');
    if let Some(rt) = &m.ret_ty {
        s.push(' ');
        s.push_str(&rt.display_name());
    }
    s
}

fn format_fn_hover(f: &FnDecl, impl_target: Option<&str>, report: Option<&CheckReport>) -> String {
    let mut out = String::new();
    out.push_str("```taut\n");
    if !f.attrs.is_empty() {
        out.push_str(&format_attrs(&f.attrs));
        out.push('\n');
    }
    out.push_str(&format_fn_sig(f));
    for r in &f.requires {
        out.push_str(&format!("\n  requires {}", expr_brief(r)));
    }
    for e in &f.ensures {
        out.push_str(&format!("\n  ensures {}", expr_brief(e)));
    }
    out.push_str("\n```");
    if let Some(t) = impl_target {
        out.push_str(&format!("\n\nMethod on `{}`", t));
    }
    if let Some(rep) = report {
        let l0 = rep.proofs.iter().filter(|p| p.tier == ProofTier::L0Fast).count();
        let l1 = rep.proofs.iter().filter(|p| p.tier == ProofTier::L1Smt).count();
        if l0 + l1 > 0 {
            out.push_str(&format!(
                "\n\n*Verification*: {} L0-fast + {} L1-Z3 proofs checked ({})",
                l0,
                l1,
                if rep.ok { "PASS" } else { "FAIL" }
            ));
        }
    }
    out
}

fn format_record_hover(r: &RecordDecl, layout: &LayoutEngine) -> String {
    let mut out = String::from("```taut\n");
    if !r.attrs.is_empty() {
        out.push_str(&format_attrs(&r.attrs));
        out.push('\n');
    }
    if r.is_pub {
        out.push_str("pub ");
    }
    out.push_str("record ");
    out.push_str(&r.name);
    if !r.type_params.is_empty() {
        out.push('[');
        out.push_str(&r.type_params.join(", "));
        out.push(']');
    }
    out.push_str(" {\n");
    for f in &r.fields {
        out.push_str(&format!("    {} {}", f.name, f.ty.display_name()));
        if let Some(w) = &f.predicate {
            out.push_str(&format!(" where {}", expr_brief(w)));
        }
        out.push('\n');
    }
    out.push_str("}\n```");

    if let Some(sl) = layout.struct_layout(&r.name) {
        let repr = if sl.is_packed {
            "@ffi.packed"
        } else if sl.is_c_repr {
            "@ffi.repr(C)"
        } else {
            "default"
        };
        out.push_str(&format!(
            "\n\n**Layout** (`{}`): `size_of = {} B`, `align_of = {} B`",
            repr, sl.size, sl.align
        ));
        if !sl.fields.is_empty() {
            out.push_str("\n\n| Field | Offset | Size | Align |\n|---|---:|---:|---:|");
            for fl in &sl.fields {
                out.push_str(&format!(
                    "\n| `{}` | `+{}` | `{} B` | `{} B` |",
                    fl.name, fl.byte_offset, fl.byte_size, fl.align
                ));
            }
        }
    }
    out
}

fn format_union_hover(u: &UnionDecl, layout: &LayoutEngine) -> String {
    let mut out = String::from("```taut\n");
    if u.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("union {} {{\n", u.name));
    for f in &u.fields {
        out.push_str(&format!("    {} {}\n", f.name, f.ty.display_name()));
    }
    out.push_str("}\n```");
    if let Some(ul) = layout.union_layout(&u.name) {
        out.push_str(&format!(
            "\n\n**C Union Layout**: `size_of = {} B`, `align_of = {} B` (all fields at offset `+0`)",
            ul.size, ul.align
        ));
    }
    out
}

fn format_bitfield_hover(b: &BitfieldDecl, layout: &LayoutEngine) -> String {
    let mut out = format!("```taut\n@bitfield({})\n", b.backing_ty.display_name());
    if b.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("record {} {{\n", b.name));
    for f in &b.fields {
        out.push_str(&format!("    @bits({}) {} {}\n", f.bits, f.name, b.backing_ty.display_name()));
    }
    out.push_str("}\n```");
    if let Some(bl) = layout.bitfield_layout(&b.name) {
        out.push_str(&format!(
            "\n\n**Bitfield Layout**: backing `{}` ({} bits used / {} bits)\n\n| Field | Bits | Mask |\n|---|---|---|",
            bl.backing.canonical_name(),
            bl.total_bits,
            bl.backing.bit_width()
        ));
        for f in &bl.fields {
            out.push_str(&format!(
                "\n| `{}` | `[{}..{})` ({}b) | `0x{:x}` |",
                f.name,
                f.bit_offset,
                f.bit_offset + f.bit_width,
                f.bit_width,
                f.mask
            ));
        }
    }
    out
}

fn format_type_alias_hover(t: &TypeAliasDecl) -> String {
    let mut out = String::from("```taut\n");
    if t.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("type {} = {}", t.name, t.base.display_name()));
    if let Some(w) = &t.predicate {
        out.push_str(&format!(" where {}", expr_brief(w)));
    }
    out.push_str("\n```");
    out
}

fn format_enum_hover(e: &EnumDecl) -> String {
    let mut out = String::from("```taut\n");
    if e.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("enum {} {{\n", e.name));
    for v in &e.variants {
        if v.fields.is_empty() {
            out.push_str(&format!("    {}\n", v.name));
        } else {
            let ps: Vec<String> = v
                .fields
                .iter()
                .map(|f| format!("{} {}", f.name, f.ty.display_name()))
                .collect();
            out.push_str(&format!("    {}({})\n", v.name, ps.join(", ")));
        }
    }
    out.push_str("}\n```");
    out
}

fn format_interface_hover(i: &InterfaceDecl) -> String {
    let mut out = String::from("```taut\n");
    if i.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("interface {} {{\n", i.name));
    for m in &i.methods {
        out.push_str(&format!("    {}\n", format_iface_method_sig(m)));
    }
    out.push_str("}\n```");
    out
}

fn format_const_hover(c: &ConstDecl) -> String {
    format!(
        "```taut\n{}const {} {} = {}\n```",
        if c.is_pub { "pub " } else { "" },
        c.name,
        c.ty.display_name(),
        expr_brief(&c.value)
    )
}

fn format_attr_decl_sig(a: &AttrDecl) -> String {
    let mut s = String::new();
    if a.is_pub {
        s.push_str("pub ");
    }
    s.push_str("attr ");
    let short = a.name.rsplit('.').next().unwrap_or(&a.name);
    s.push_str(short);
    if !a.params.is_empty() {
        s.push('(');
        let ps: Vec<String> = a
            .params
            .iter()
            .map(|p| {
                if p.is_variadic {
                    format!("...{} {}", p.name, p.ty.display_name())
                } else {
                    format!("{} {}", p.name, p.ty.display_name())
                }
            })
            .collect();
        s.push_str(&ps.join(", "));
        s.push(')');
    }
    s
}

fn format_attr_decl_hover(a: &AttrDecl) -> String {
    let mut out = format!("```taut\n{}\n```", format_attr_decl_sig(a));
    if let Some(doc) = attribute_hover(&a.name).or_else(|| {
        let short = a.name.rsplit('.').next().unwrap_or(&a.name);
        if a.name.starts_with("std.web.app.") {
            attribute_hover(&format!("web.{}", short))
        } else if a.name.starts_with("std.lock.") {
            attribute_hover(&format!("lock.{}", short))
        } else {
            None
        }
    }) {
        if let Some((_, rest)) = doc.split_once("\n\n") {
            out.push_str("\n\n");
            out.push_str(rest);
        }
    } else {
        out.push_str(&format!(
            "\n\nDeclared Taut compile-time attribute (`@{}`).",
            a.canonical()
        ));
    }
    out
}

fn format_macro_hover(m: &MacroDecl) -> String {
    format!(
        "```taut\n{}macro {}({})\n```\n\nCompile-time declarative AST macro.",
        if m.is_pub { "pub " } else { "" },
        m.name,
        m.params.join(", ")
    )
}

fn format_item_hover(
    prog: &Program,
    layout: &LayoutEngine,
    report: Option<&CheckReport>,
    name: &str,
) -> Option<String> {
    for item in prog.items.iter().chain(prog.comptime_items.iter()) {
        match item {
            Item::Fn(f) if f.name == name => return Some(format_fn_hover(f, None, report)),
            Item::Record(r) if r.name == name => return Some(format_record_hover(r, layout)),
            Item::Union(u) if u.name == name => return Some(format_union_hover(u, layout)),
            Item::Bitfield(b) if b.name == name => return Some(format_bitfield_hover(b, layout)),
            Item::Enum(e) if e.name == name => return Some(format_enum_hover(e)),
            Item::Interface(i) if i.name == name => return Some(format_interface_hover(i)),
            Item::TypeAlias(t) if t.name == name => return Some(format_type_alias_hover(t)),
            Item::Const(c) if c.name == name => return Some(format_const_hover(c)),
            Item::Macro(m) if m.name == name => return Some(format_macro_hover(m)),
            Item::AttrDecl(a) if a.name == name => return Some(format_attr_decl_hover(a)),
            _ => {}
        }
    }
    None
}

fn expr_brief(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Int(n) => n.to_string(),
        ExprKind::Float(f) => f.to_string(),
        ExprKind::Bool(b) => b.to_string(),
        ExprKind::Str(s) => format!("{:?}", s),
        ExprKind::Ident(s) => s.clone(),
        ExprKind::Binary { op, left, right } => {
            let op_s = match op {
                taut_syntax::BinOp::Add => "+",
                taut_syntax::BinOp::Sub => "-",
                taut_syntax::BinOp::Mul => "*",
                taut_syntax::BinOp::Div => "/",
                taut_syntax::BinOp::Mod => "%",
                taut_syntax::BinOp::MatMul => "@",
                taut_syntax::BinOp::Eq => "==",
                taut_syntax::BinOp::Ne => "!=",
                taut_syntax::BinOp::Lt => "<",
                taut_syntax::BinOp::Le => "<=",
                taut_syntax::BinOp::Gt => ">",
                taut_syntax::BinOp::Ge => ">=",
                taut_syntax::BinOp::And => "&&",
                taut_syntax::BinOp::Or => "||",
                taut_syntax::BinOp::BitAnd => "&",
                taut_syntax::BinOp::BitOr => "|",
                taut_syntax::BinOp::BitXor => "^",
                taut_syntax::BinOp::Shl => "<<",
                taut_syntax::BinOp::Shr => ">>",
                taut_syntax::BinOp::Implies => "==>",
                taut_syntax::BinOp::Concat => "++",
            };
            format!("{} {} {}", expr_brief(left), op_s, expr_brief(right))
        }
        ExprKind::Field { target, field } => format!("{}.{}", expr_brief(target), field),
        ExprKind::Call { callee, args } => {
            let a: Vec<String> = args.iter().map(|x| expr_brief(&x.value)).collect();
            format!("{}({})", expr_brief(callee), a.join(", "))
        }
        _ => "...".into(),
    }
}

fn builtin_hover(word: &str) -> Option<String> {
    let desc = match word {
        "Int" | "Int64" => "`Int` (`Int64`): 64-bit signed integer (`i64`, 8 bytes).",
        "Int8" => "`Int8`: 8-bit signed integer (`i8`, 1 byte, `-128..=127`).",
        "Int16" => "`Int16`: 16-bit signed integer (`i16`, 2 bytes).",
        "Int32" => "`Int32`: 32-bit signed integer (`i32`, 4 bytes).",
        "UInt8" | "Byte" => "`UInt8` (`Byte`): 8-bit unsigned integer (`u8`, 1 byte, `0..=255`).",
        "UInt16" => "`UInt16`: 16-bit unsigned integer (`u16`, 2 bytes).",
        "UInt32" => "`UInt32`: 32-bit unsigned integer (`u32`, 4 bytes).",
        "UInt64" | "USize" => "`UInt64` / `USize`: 64-bit unsigned integer (`u64`, 8 bytes).",
        "Float" | "Float64" => "`Float` (`Float64`): IEEE-754 64-bit floating-point (`f64`).",
        "Float32" => "`Float32`: IEEE-754 32-bit floating-point (`f32`).",
        "Float32x4" => "`Float32x4`: 128-bit SIMD vector (`<4 x float>`, 16-byte aligned, LLVM native vector IR).",
        "Float64x4" => "`Float64x4`: 256-bit SIMD vector (`<4 x double>`, 32-byte aligned, LLVM native vector IR).",
        "Int32x4" => "`Int32x4`: 128-bit SIMD vector (`<4 x i32>`).",
        "UInt8x16" => "`UInt8x16`: 128-bit SIMD vector (`<16 x i8>`).",
        "Text" => "`Text`: UTF-8 immutable value-semantic string with Perceus RC & COW.",
        "Bytes" => "`Bytes`: Owned byte buffer with Perceus RC & zero-copy `BytesSlice` views.",
        "Channel" => "`Channel[T]`: Bounded lock-safe MPMC OS-thread channel.",
        "Mutex" => "`Mutex[T]`: OS mutex protecting value `T` across threads.",
        "Weak" => "`Weak[T]`: Non-owning Perceus weak reference for breaking reference cycles (`weak_new`, `w.upgrade() -> Option[T]`, `w.is_alive() -> Bool`).",
        "Drop" => "`interface Drop { fn drop(inout self) }`: Deterministic RAII destructor invoked automatically by Perceus RC when reference count drops to zero.",
        "Add" => "`interface Add { pure fn add(self, other Self) Self }`: Operator overloading interface for `+`.",
        "Sub" => "`interface Sub { pure fn sub(self, other Self) Self }`: Operator overloading interface for `-`.",
        "Mul" => "`interface Mul { pure fn mul(self, other Self) Self }`: Operator overloading interface for `*`.",
        "Div" => "`interface Div { pure fn div(self, other Self) Self }`: Operator overloading interface for `/`.",
        "MatMul" => "`interface MatMul { pure fn matmul(self, other Self) Self }`: Operator overloading interface for matrix multiplication `@`.",
        "Neg" => "`interface Neg { pure fn neg(self) Self }`: Operator overloading interface for unary `-`.",
        "Index" => "`interface Index { type Key; type Output; pure fn index(self, key Self.Key) Self.Output }`: Operator overloading interface for `x[k]`.",
        "panic" => "`panic(msg Text)`: Aborts execution cleanly with a zero-allocation Taut stack backtrace (exit code 101 in AOT, clean RC unwind in JIT).",
        "weak_new" => "`weak_new(val T) Weak[T]`: Creates a non-owning weak reference to an RC-managed value `val`.",
        "weak_upgrade" => "`weak_upgrade(w Weak[T]) Option[T]`: Upgrades a weak reference to `Some(val)` if still alive, or `None` if already dropped.",
        "weak_is_alive" => "`weak_is_alive(w Weak[T]) Bool`: Returns `true` if the target referenced by `w` is still alive.",
        "c_fn_ptr" => "`c_fn_ptr(fn_name) Ptr[CVoid]`: Synthesizes a C ABI callback trampoline for a concrete synchronous top-level Taut function (e.g. for `qsort` or C FFI callbacks).",
        "TimeZone" => "`TimeZone` (`std/time/time.taut`): UTC, Fixed offset, Local OS offset, and IANA time zones with US/EU DST rules (`ZonedDateTime`).",
        "gzip_compress" => "`gzip_compress(data Bytes) Bytes` (`std/encoding/compress.taut`): Pure-Taut RFC 1952 GZIP / RFC 1951 Deflate compressor.",
        "gzip_decompress" => "`gzip_decompress(data Bytes) Result[Bytes, Text]` (`std/encoding/compress.taut`): Pure-Taut RFC 1952 GZIP / RFC 1951 Stored+Fixed+Dynamic Huffman decompressor.",
        "Store" => "`Store[T]`: Generational arena with ABA-safe `Handle[T]`.",
        "comptime" => "`comptime`: Compile-time evaluation (`comptime { ... }`, `comptime fn`, `comptime if`, `comptime for`).",
        "size_of" => "`size_of[T]() USize`: Compile-time byte size of type `T`.",
        "align_of" => "`align_of[T]() USize`: Compile-time byte alignment of type `T`.",
        "offset_of" => "`offset_of(T, \"field\") USize`: Compile-time byte offset of field in `@ffi.repr(C)`/`@ffi.packed` record.",
        "refine_cast" => "`refine_cast[T](x)`: Subtype-dependent refinement cast — returns `T` (zero-cost) when `S <: T` is proved, `Result[T, Text]` when `S ∩ T ≠ ∅`, or compile error `E0416` when disjoint.",
        "is_subtype" => "`is_subtype[S, T]() Bool`: Compile-time predicate (in `comptime if`) testing whether refinement type `S` statically implies `T`.",
        "ghost" => "`@ghost` / `ghost { ... }`: Statically verified proof fields, functions, and blocks erased completely before codegen (zero runtime overhead).",
        "lemma" => "`@verify.lemma pure fn name(...) requires ... ensures ... { ... }`: Zero-overhead proof lemma whose `ensures` facts are injected into callers.",
        "old" => "`old(expr)`: Refers to the pre-state value of an `inout` parameter or field inside `ensures` postconditions.",
        "decreases" => "`decreases expr`: Loop termination variant proved `>= 0` and strictly decreasing on every `while` iteration (`E0433`).",
        "quote" => "`quote expr { ... }` / `quote items { ... }`: Hygienic AST fragment quoting for declarative macros (ADR-0004).",
        "unquote" => "`unquote(x)`: Splices a macro argument AST into a hygienic `quote` fragment while preserving caller lexical bindings.",
        "implements" => "`implements[T, I]() Bool`: Compile-time predicate testing whether type `T` implements interface `I`.",
        "has_attr" => "`has_attr(info, \"name\") Bool`: Compile-time reflection helper checking whether a `TypeInfo` or `FieldInfo` carries attribute `@name` (ADR-0005).",
        "derive_impl" => "`@derive_impl(Trait)`: Registers a `comptime fn(info TypeInfo) Text` generator invoked by `@derive(Trait)` (ADR-0005).",
        "verify.strict_match" | "strict_match" => "`@verify.strict_match`: Enforces explicit pattern coverage without top-level wildcard `_` fallback (`E0302`, ADR-0004).",
        "evolve.migration" | "migration" => "`@evolve.migration(entity = \"T\", from = \"v1\", to = \"v2\", down = fn_name)`: Registers pure-function schema evolution verified by `taut evolve check`.",
        _ => return None,
    };
    Some(desc.to_string())
}

fn guess_var_type_in_source(src: &str, var_name: &str) -> Option<String> {
    // 1. Parameter pattern: `var_name TypeName` inside `(...)`
    for line in src.lines() {
        let tokens: Vec<&str> = line
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|t| !t.is_empty())
            .collect();
        for w in tokens.windows(2) {
            if w[0] == var_name && w[1].chars().next().is_some_and(|c| c.is_uppercase()) {
                return Some(w[1].to_string());
            }
        }
        // 2. Binding pattern: `let var_name = TypeName {` or `var var_name = TypeName.new(`
        for prefix in [format!("let {} = ", var_name), format!("var {} = ", var_name)] {
            if let Some(idx) = line.find(&prefix) {
                let rest = line[idx + prefix.len()..].trim();
                let ty_tok: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                if ty_tok.chars().next().is_some_and(|c| c.is_uppercase()) {
                    return Some(ty_tok);
                }
            }
        }
    }
    None
}

fn infer_let_inlay_type(
    expr: &Expr,
    prog: &Program,
    locals: &BTreeMap<String, String>,
) -> Option<String> {
    match &expr.kind {
        ExprKind::Int(_) => Some("Int".into()),
        ExprKind::Float(_) => Some("Float".into()),
        ExprKind::Bool(_) => Some("Bool".into()),
        ExprKind::Str(_) => Some("Text".into()),
        ExprKind::Ident(s) => locals.get(s).cloned(),
        ExprKind::RecordLit { name, .. } => Some(name.clone()),
        ExprKind::Cast { ty, .. } => Some(ty.display_name()),
        ExprKind::List(es) => {
            let elem = es
                .first()
                .and_then(|e| infer_let_inlay_type(e, prog, locals))
                .unwrap_or_else(|| "Any".into());
            Some(format!("List[{}]", elem))
        }
        ExprKind::Tuple(es) => {
            let parts: Vec<String> = es
                .iter()
                .map(|e| infer_let_inlay_type(e, prog, locals).unwrap_or_else(|| "_".into()))
                .collect();
            Some(format!("({})", parts.join(", ")))
        }
        ExprKind::Unary { op, expr: inner } => match op {
            taut_syntax::UnOp::Not => Some("Bool".into()),
            _ => infer_let_inlay_type(inner, prog, locals),
        },
        ExprKind::Binary { op, left, right } => match op {
            taut_syntax::BinOp::Eq
            | taut_syntax::BinOp::Ne
            | taut_syntax::BinOp::Lt
            | taut_syntax::BinOp::Le
            | taut_syntax::BinOp::Gt
            | taut_syntax::BinOp::Ge
            | taut_syntax::BinOp::And
            | taut_syntax::BinOp::Or
            | taut_syntax::BinOp::Implies => Some("Bool".into()),
            taut_syntax::BinOp::Concat => Some("Text".into()),
            _ => infer_let_inlay_type(left, prog, locals)
                .or_else(|| infer_let_inlay_type(right, prog, locals)),
        },
        ExprKind::Field { target, field } => {
            let recv_ty = infer_let_inlay_type(target, prog, locals)?;
            let short_recv = recv_ty.rsplit("__").next().unwrap_or(&recv_ty);
            for item in &prog.items {
                if let Item::Record(r) = item {
                    let rshort = r.name.rsplit("__").next().unwrap_or(&r.name);
                    if r.name == recv_ty || rshort == short_recv {
                        if let Some(f) = r.fields.iter().find(|fd| fd.name == *field) {
                            return Some(f.ty.display_name());
                        }
                    }
                }
            }
            None
        }
        ExprKind::Call { callee, .. } => {
            let fname = match &callee.kind {
                ExprKind::Ident(s) => Some(s.as_str()),
                ExprKind::Field { field, .. } => Some(field.as_str()),
                _ => None,
            }?;
            match fname {
                "len" | "byte_at" | "float_to_int" | "time_now_ms" | "thread_spawn"
                | "thread_join" | "task_spawn" | "task_join" => return Some("Int".into()),
                "int_to_float" | "parse_float" => return Some("Float".into()),
                "is_finite" | "float_is_nan" => return Some("Bool".into()),
                "str_slice" | "str_concat" | "float_to_text" | "int_to_text" => {
                    return Some("Text".into())
                }
                "atomic_new" => return Some("AtomicInt".into()),
                _ => {}
            }
            for item in &prog.items {
                match item {
                    Item::Fn(f) if f.name == fname || f.name.ends_with(&format!("__{}", fname)) => {
                        if let Some(rt) = &f.ret_ty {
                            return Some(rt.display_name());
                        }
                    }
                    Item::Impl(imp) => {
                        for m in &imp.methods {
                            if m.name == fname {
                                if let Some(rt) = &m.ret_ty {
                                    return Some(rt.display_name());
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        ExprKind::If { then_block, else_branch, .. } => then_block
            .tail
            .as_deref()
            .and_then(|e| infer_let_inlay_type(e, prog, locals))
            .or_else(|| {
                else_branch
                    .as_deref()
                    .and_then(|e| infer_let_inlay_type(e, prog, locals))
            }),
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => b
            .tail
            .as_deref()
            .and_then(|e| infer_let_inlay_type(e, prog, locals)),
        _ => None,
    }
}

fn collect_inferred_let_hints(
    blk: &Block,
    prog: &Program,
    locals: &mut BTreeMap<String, String>,
    lines: &[&str],
    hints: &mut Vec<Value>,
) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, ty, value, span, .. } => {
                if let Some(t) = ty {
                    locals.insert(name.clone(), t.display_name());
                } else if name != "_" {
                    if let Some(inferred) = infer_let_inlay_type(value, prog, locals) {
                        locals.insert(name.clone(), inferred.clone());
                        let ln = span.line.saturating_sub(1) as u32;
                        if let Some(line_str) = lines.get(ln as usize) {
                            let pat_let = format!("let {}", name);
                            let pat_var = format!("var {}", name);
                            let col_opt = line_str
                                .find(&pat_let)
                                .map(|i| i + pat_let.len())
                                .or_else(|| line_str.find(&pat_var).map(|i| i + pat_var.len()));
                            if let Some(col) = col_opt {
                                hints.push(json!({
                                    "position": { "line": ln, "character": col as u32 },
                                    "label": format!(": {}", inferred),
                                    "kind": 1,
                                    "paddingLeft": false,
                                    "paddingRight": false,
                                    "tooltip": format!("Inferred type `{}` for `{}`", inferred, name)
                                }));
                            }
                        }
                    }
                }
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } | Stmt::Mutate { body, .. } => {
                collect_inferred_let_hints(body, prog, locals, lines, hints);
            }
            _ => {}
        }
    }
}

fn format_tensor_shape_hint(ty: &TypeExpr) -> Option<String> {
    let TypeExpr::Named { name, args, .. } = ty else {
        return None;
    };
    if !matches!(name.as_str(), "Tensor" | "Matrix" | "Tensor3D" | "Tensor4D") || args.is_empty() {
        return None;
    }
    let mut dims: Vec<i64> = Vec::new();
    let mut dtype = "Float32".to_string();
    for a in args {
        if let Some((k, v)) = a.as_named_arg() {
            if k == "DType" {
                dtype = v.display_name();
            }
            continue;
        }
        let d = a.display_name();
        if let Ok(n) = d.parse::<i64>() {
            dims.push(n);
        } else if ScalarKind::from_name(&d).is_some() {
            dtype = d;
        }
    }
    if dims.is_empty() {
        return None;
    }
    let numel: i64 = dims.iter().try_fold(1i64, |acc, &x| acc.checked_mul(x))?;
    let elem_bytes = ScalarKind::from_name(&dtype).map(|k| k.byte_size() as i64).unwrap_or(4);
    let total_bytes = numel.checked_mul(elem_bytes)?;
    let byte_str = if total_bytes >= 1024 * 1024 {
        format!("{}MB", total_bytes / (1024 * 1024))
    } else if total_bytes >= 1024 {
        format!("{}KB", total_bytes / 1024)
    } else {
        format!("{}B", total_bytes)
    };
    Some(format!(
        "rank={}, numel={}, {} {}",
        dims.len(),
        numel,
        byte_str,
        dtype
    ))
}

fn collect_call_sites_expr(expr: &Expr, out: &mut Vec<(String, Span)>) {
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            match &callee.kind {
                ExprKind::Ident(name) => out.push((name.clone(), callee.span)),
                ExprKind::Field { target, field } => {
                    out.push((field.clone(), callee.span));
                    collect_call_sites_expr(target, out);
                }
                ExprKind::GenericInst { expr: inner, .. } => {
                    match &inner.kind {
                        ExprKind::Ident(name) => out.push((name.clone(), inner.span)),
                        ExprKind::Field { target, field } => {
                            out.push((field.clone(), inner.span));
                            collect_call_sites_expr(target, out);
                        }
                        _ => collect_call_sites_expr(inner, out),
                    }
                }
                _ => collect_call_sites_expr(callee, out),
            }
            for a in args {
                collect_call_sites_expr(&a.value, out);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_call_sites_expr(left, out);
            collect_call_sites_expr(right, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e) => collect_call_sites_expr(e, out),
        ExprKind::Index { target, index } => {
            collect_call_sites_expr(target, out);
            collect_call_sites_expr(index, out);
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_call_sites_expr(e, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_call_sites_expr(v, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_call_sites_expr(cond, out);
            collect_call_sites_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_call_sites_expr(eb, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => collect_call_sites_block(b, out),
        ExprKind::Match { scrutinee, arms } => {
            collect_call_sites_expr(scrutinee, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_call_sites_expr(g, out);
                }
                collect_call_sites_expr(&arm.body, out);
            }
        }
        ExprKind::Lambda { body, .. } => collect_call_sites_expr(body, out),
        _ => {}
    }
}

fn collect_call_sites_block(blk: &Block, out: &mut Vec<(String, Span)>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                collect_call_sites_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_call_sites_expr(target, out);
                collect_call_sites_expr(value, out);
            }
            Stmt::Expr { expr, .. }
            | Stmt::Assert { cond: expr, .. }
            | Stmt::Return { value: Some(expr), .. } => {
                collect_call_sites_expr(expr, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_call_sites_expr(cond, out);
                collect_call_sites_block(body, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_call_sites_expr(iter, out);
                collect_call_sites_block(body, out);
            }
            Stmt::Defer { body, .. } | Stmt::Mutate { body, .. } | Stmt::Ghost { body, .. } => {
                collect_call_sites_block(body, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_call_sites_expr(t, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn frame(msg: &Value) -> Vec<u8> {
        let body = serde_json::to_vec(msg).unwrap();
        let mut out = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        out.extend_from_slice(&body);
        out
    }

    fn read_all_messages(bytes: &[u8]) -> Vec<Value> {
        let mut cur = Cursor::new(bytes);
        let mut msgs = Vec::new();
        while let Ok(Some(v)) = read_lsp_message(&mut cur) {
            msgs.push(v);
        }
        msgs
    }

    #[test]
    fn lsp_full_protocol_lifecycle_diagnostics_hover_def_completion_symbols_fmt() {
        let sample_src = r#"import std.ffi
@ffi.repr(C)
pub record Packet {
    kind UInt8
    len  UInt16
    seq  UInt32
}

pub type Port = Int where 1 <= self && self <= 65535

pub pure fn double_port(p Port) Int
    ensures result >= 2
{
    p * 2
}

pub fn bad_call() Int {
    let pkt = Packet { kind = 1, len = 4, seq = 9 }
    let x = double_port(0)
    pkt.
    x
}
"#;
        // First open valid code (without `pkt.`) to test diagnostics + hover + definition + completion + symbols + fmt
        let valid_with_refinement_err = sample_src.replace("    pkt.\n", "");
        // Package loading includes sibling .taut files; isolate the overlay from other tests.
        let dir = std::env::temp_dir().join(format!("taut_lsp_lifecycle_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let uri = path_to_uri(&dir.canonicalize().unwrap().join("main.taut"));

        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "initialized", "params": {}
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": valid_with_refinement_err } }
        })));
        // Hover over `Packet` (line 2, col 12) -> should include @ffi.repr(C) layout (`size_of = 8 B`)!
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 2, "character": 12 } }
        })));
        // Hover over `double_port` at callsite (line 18, col 14)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 18, "character": 14 } }
        })));
        // Go to definition of `double_port` from callsite (line 18, col 14) -> line 10!
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/definition",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 18, "character": 14 } }
        })));
        // Document symbols
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 5, "method": "textDocument/documentSymbol",
            "params": { "textDocument": { "uri": uri } }
        })));
        // Completion after `pkt.` (update text to include `pkt.`)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 6, "method": "textDocument/completion",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 17, "character": 4 } }
        })));
        // Formatting
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 7, "method": "textDocument/formatting",
            "params": { "textDocument": { "uri": uri }, "options": { "tabSize": 4, "insertSpaces": true } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 8, "method": "shutdown", "params": null
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "exit", "params": null
        })));

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut reader, &mut output));

        let msgs = read_all_messages(&output);
        std::fs::remove_dir(dir).unwrap();
        // 1. Initialize response advertises capabilities
        let init_resp = msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap();
        assert_eq!(init_resp["result"]["capabilities"]["hoverProvider"], json!(true));
        assert_eq!(init_resp["result"]["capabilities"]["definitionProvider"], json!(true));

        // 2. publishDiagnostics catches `double_port(0)` refinement violation!
        let diag_notif = msgs
            .iter()
            .find(|m| m.get("method") == Some(&json!("textDocument/publishDiagnostics")))
            .unwrap();
        let diags = diag_notif["params"]["diagnostics"].as_array().unwrap();
        assert!(!diags.is_empty(), "expected refinement diagnostic for double_port(0)");

        // 3. Hover over `@ffi.repr(C)` record `Packet` includes exact byte layout
        let hover_pkt = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
        let hover_md = hover_pkt["result"]["contents"]["value"].as_str().unwrap();
        assert!(hover_md.contains("@ffi.repr(C)"), "hover missing @ffi.repr(C): {}", hover_md);
        assert!(hover_md.contains("size_of = 8 B"), "hover missing size_of = 8 B: {}", hover_md);

        // 4. Hover over `double_port` includes `ensures result >= 2`
        let hover_fn = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap();
        let hover_fn_md = hover_fn["result"]["contents"]["value"].as_str().unwrap();
        assert!(hover_fn_md.contains("ensures result >= 2"), "hover_fn={}", hover_fn_md);

        // 5. Definition of `double_port` jumps to line 10 (0-based)
        let def_resp = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap();
        assert_eq!(def_resp["result"]["range"]["start"]["line"], json!(10));

        // 6. Document symbols include Packet, Port, double_port, bad_call
        let sym_resp = msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap();
        let syms = sym_resp["result"].as_array().unwrap();
        assert!(syms.iter().any(|s| s["name"] == json!("Packet")));
        assert!(syms.iter().any(|s| s["name"] == json!("double_port")));

        // 7. Completion includes in-scope symbols & keywords
        let comp_resp = msgs.iter().find(|m| m.get("id") == Some(&json!(6))).unwrap();
        let comps = comp_resp["result"].as_array().unwrap();
        assert!(comps.iter().any(|c| c["label"] == json!("double_port")));
        assert!(comps.iter().any(|c| c["label"] == json!("Float32x4")));
    }

    #[test]
    fn lsp_hover_resolves_subtype_dependent_refine_cast_return_types() {
        let src = r#"pub type Range3to5 = Int where self >= 3 && self <= 5
pub type Range2to6 = Int where self >= 2 && self <= 6
pub type Range2to4 = Int where self >= 2 && self <= 4

pub pure fn demo(r Range3to5) Int {
    let a = refine_cast[Range2to6](r)
    let b = refine_cast[Range2to4](r)
    let _ = b
    a
}
"#;
        let uri = "file:///tmp/taut_lsp_refine_cast.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        // Line 5: `    let a = refine_cast[Range2to6](r)` -> hover on `refine_cast` (col 15)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 5, "character": 15 } }
        })));
        // Line 6: `    let b = refine_cast[Range2to4](r)` -> hover on `refine_cast` (col 15)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 6, "character": 15 } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "shutdown", "params": null
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "exit", "params": null
        })));

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut reader, &mut output));

        let msgs = read_all_messages(&output);
        let h_widen = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
        let md_widen = h_widen["result"]["contents"]["value"].as_str().unwrap();
        assert!(
            md_widen.contains("refine_cast -> Range2to6"),
            "expected widening hover `Range2to6`, got: {}",
            md_widen
        );
        let h_narrow = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap();
        let md_narrow = h_narrow["result"]["contents"]["value"].as_str().unwrap();
        assert!(
            md_narrow.contains("refine_cast -> Result[Range2to4, Text]"),
            "expected narrowing hover `Result[Range2to4, Text]`, got: {}",
            md_narrow
        );
    }

    #[test]
    fn lsp_inlay_hints_code_actions_references_rename_and_semantic_tokens() {
        let src = r#"pub type Range[LO Int, HI Int] = Int where self >= LO && self <= HI
pub record Boxed { val Int where self >= 0 }

pub fn demo(r Range[3, 5], inout b Boxed) Int {
    let w = refine_cast[Range[2, 6]](r)
    let bad Range[2, 4] = r as Range[2, 4]
    b.val = 10
    w + bad
}
"#;
        let uri = "file:///tmp/taut_lsp_killer.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/inlayHint",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/codeAction",
            "params": { "textDocument": { "uri": uri }, "range": { "start": { "line": 4, "character": 0 }, "end": { "line": 7, "character": 0 } } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/references",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 3, "character": 12 } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 5, "method": "textDocument/rename",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 3, "character": 12 }, "newName": "val_r" }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 6, "method": "textDocument/semanticTokens/full",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 7, "method": "shutdown", "params": null })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "exit", "params": null })));

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut reader, &mut output));

        let msgs = read_all_messages(&output);
        let hints = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"].as_array().unwrap();
        assert!(
            hints.iter().any(|h| h["label"].as_str().unwrap_or("").contains("-> Range[2, 6]")),
            "expected inlayHint for refine_cast -> Range[2, 6], got {:?}",
            hints
        );
        let actions = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"].as_array().unwrap();
        assert!(
            actions.iter().any(|a| a["title"].as_str().unwrap_or("").contains("as?")),
            "expected E0410 quickfix to `as?`, got {:?}",
            actions
        );
        assert!(
            actions.iter().any(|a| a["title"].as_str().unwrap_or("").contains("mutate b")),
            "expected E0420 quickfix wrapping in `mutate b`, got {:?}",
            actions
        );
        let refs = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap()["result"].as_array().unwrap();
        assert!(refs.len() >= 3, "expected >= 3 references for `r`, got {:?}", refs);
        let ren = &msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap()["result"]["changes"][uri];
        assert!(ren.as_array().unwrap().len() >= 3, "expected >= 3 rename edits");
        let sem = msgs.iter().find(|m| m.get("id") == Some(&json!(6))).unwrap()["result"]["data"].as_array().unwrap();
        assert!(sem.len() >= 25 && sem.len() % 5 == 0, "expected valid semantic token tuples");
    }

    #[test]
    fn lsp_signature_help_workspace_symbol_and_code_lens() {
        let src = r#"import std.verify
@verify.checkfree
pub pure fn safe_add(a Int where 0 <= self && self <= 100, b Int where 0 <= self && self <= 100) Int {
    a + b
}

@test
fn test_safe_add() {
    let v = safe_add(10, 20)
    assert v == 30
}
"#;
        let uri = "file:///tmp/taut_lsp_r4.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/signatureHelp",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 8, "character": 25 } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "workspace/symbol",
            "params": { "query": "safe_add" }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/codeLens",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 5, "method": "shutdown", "params": null })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "exit", "params": null })));

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut reader, &mut output));

        let msgs = read_all_messages(&output);
        let init = msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap();
        assert!(init["result"]["capabilities"]["signatureHelpProvider"].is_object());
        assert_eq!(init["result"]["capabilities"]["workspaceSymbolProvider"], json!(true));
        assert!(init["result"]["capabilities"]["codeLensProvider"].is_object());

        let sig = &msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"];
        assert_eq!(sig["activeParameter"], json!(1));
        assert!(sig["signatures"][0]["label"].as_str().unwrap().contains("fn safe_add("));

        let wsyms = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"].as_array().unwrap();
        assert!(wsyms.iter().any(|s| s["name"] == "safe_add") && wsyms.iter().any(|s| s["name"] == "test_safe_add"));

        let lenses = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap()["result"].as_array().unwrap();
        assert!(
            lenses.iter().any(|l| l["command"]["title"].as_str().unwrap_or("").contains("▶ Run Test")),
            "expected Run Test CodeLens, got {:?}",
            lenses
        );
        assert!(
            lenses.iter().any(|l| l["command"]["title"].as_str().unwrap_or("").contains("@verify.checkfree")),
            "expected @verify.checkfree CodeLens badge, got {:?}",
            lenses
        );
    }

    #[test]
    fn lsp_h5_gpu_code_lens_and_counterexample_quickfix() {
        let gpu_src = r#"import std.nn.gpu
@gpu.kernel("elementwise")
pub pure fn add_bias(x List[Float32], b List[Float32], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x() as Int
    if i < (n as Int) {
        out[i] = x[i] + b[i]
    }
}

@gpu.kernel("elementwise")
pub pure fn relu_act(x List[Float32], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x() as Int
    if i < (n as Int) {
        let v = x[i]
        out[i] = if v > (0.0 as Float32) { v } else { 0.0 as Float32 }
    }
}

@gpu.graph
pub pure fn mlp_graph(x List[Float32], b List[Float32], n UInt32) List[Float32] {
    var biased List[Float32] = list_filled(16, 0.0 as Float32)
    var out List[Float32] = list_filled(16, 0.0 as Float32)
    add_bias(x, b, biased, n)
    relu_act(biased, out, n)
    out
}
"#;
        let bad_src = r#"pub type Pos = Int where self > 0
pub pure fn bad_pos(x Int where self >= 0) Pos {
    x
}
"#;
        let gpu_uri = "file:///tmp/taut_lsp_h5_gpu.taut";
        let bad_uri = "file:///tmp/taut_lsp_h5_bad.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": gpu_uri, "languageId": "taut", "version": 1, "text": gpu_src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/codeLens",
            "params": { "textDocument": { "uri": gpu_uri } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": bad_uri, "languageId": "taut", "version": 1, "text": bad_src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/codeAction",
            "params": {
                "textDocument": { "uri": bad_uri },
                "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 3, "character": 0 } },
                "context": { "diagnostics": [] }
            }
        })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 4, "method": "shutdown", "params": null })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "exit", "params": null })));

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut reader, &mut output));

        let msgs = read_all_messages(&output);
        let lenses = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"].as_array().unwrap();
        assert!(
            lenses.iter().any(|l| {
                let t = l["command"]["title"].as_str().unwrap_or("");
                t.contains("@gpu.kernel")
                    && t.contains("E0842 barrier-uniform")
                    && t.contains("E0843 write-disjoint unproved")
                    && !t.contains("race-free")
            }),
            "expected honest @gpu.kernel CodeLens without false race-free claim, got {:?}",
            lenses
        );
        assert!(
            lenses.iter().any(|l| {
                let t = l["command"]["title"].as_str().unwrap_or("");
                t.contains("@gpu.graph") && t.contains("add_bias__fused__relu_act")
            }),
            "expected @gpu.graph fusion CodeLens, got {:?}",
            lenses
        );

        let actions = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"].as_array().unwrap();
        assert!(
            actions.iter().any(|a| {
                a["title"].as_str().unwrap_or("").contains("counterexample unit test")
                    && a["edit"]["changes"][bad_uri][0]["newText"]
                        .as_str()
                        .unwrap_or("")
                        .contains("@test fn ")
            }),
            "expected Z3 counterexample unit test quickfix, got {:?}",
            actions
        );
    }

    #[test]
    fn lsp_tensor_shape_and_dtype_inlay_hints() {
        let src = r#"pub type Positive = Int where self >= 1
pub record NdTensor[DType = Float32] {
    shape List[Positive]
    data  List[DType]
}
pub type Tensor[...Shape Int, DType = Float32] =
    NdTensor[DType] where len(self.shape) == len(Shape) && len(self.data) == prod(Shape)

pub pure fn inspect_tensor(t Tensor[1, 1, 2, 3, 4, DType = Float16]) Int {
    let x Tensor[1, 1, 2, 3, 4, DType = Float16] = t
    len(x.data)
}
"#;
        let uri = "file:///tmp/tensor_lsp_test.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/inlayHint",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 3, "method": "shutdown", "params": null })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "exit", "params": null })));

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut reader, &mut output));

        let msgs = read_all_messages(&output);
        let hints = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"].as_array().unwrap();
        assert!(
            hints.iter().any(|h| {
                let lbl = h["label"].as_str().unwrap_or("");
                lbl.contains("rank=5") && lbl.contains("numel=24") && lbl.contains("48B Float16")
            }),
            "expected Tensor[1,1,2,3,4,DType=Float16] inlay hint (rank=5, numel=24, 48B Float16), got {:?}",
            hints
        );
    }

    #[test]
    fn cli_and_lsp_matching_engine_partial_fill_contract_diagnostics_ux() {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let me_path = repo_root.join("examples/dogfood/matching_engine.taut");
        let me_src = std::fs::read_to_string(&me_path).expect("read matching_engine.taut");

        // 1. Correct implementation (`examples/dogfood/matching_engine.taut` with `apply_partial_fill`) -> PASS in CLI & LSP
        let ok_prog = taut_syntax::load_program_with_imports(&me_path).expect("load matching_engine.taut");
        let ok_rep = taut_verify::check_program(&ok_prog);
        assert!(ok_rep.ok, "correct matching_engine.taut must verify cleanly: {:?}", ok_rep.diagnostics);

        let me_uri = format!("file://{}", std::fs::canonicalize(&me_path).unwrap().display());
        let run_lsp_diags = |uri: &str, text: &str| -> Vec<Value> {
            let mut input = Vec::new();
            input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
            input.extend_from_slice(&frame(&json!({
                "jsonrpc": "2.0", "method": "textDocument/didOpen",
                "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": text } }
            })));
            input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": null })));
            input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "exit", "params": null })));
            let mut reader = Cursor::new(input);
            let mut output = Vec::new();
            let mut server = LspServer::new();
            assert!(server.run_loop(&mut reader, &mut output));
            let msgs = read_all_messages(&output);
            msgs.into_iter()
                .find(|m| m.get("method").and_then(|v| v.as_str()) == Some("textDocument/publishDiagnostics"))
                .expect("publishDiagnostics notification")["params"]["diagnostics"]
                .as_array()
                .unwrap()
                .clone()
        };

        let ok_lsp_diags = run_lsp_diags(&me_uri, &me_src);
        assert!(
            ok_lsp_diags.is_empty(),
            "LSP should publish 0 diagnostics for valid matching_engine.taut, got {:?}",
            ok_lsp_diags
        );

        // 2. Boundary-buggy implementation: off-by-one `remaining_qty = o.qty - fill_qty - 1`
        //    (Note: matching_engine.taut imports `std/db/sqlite.taut` with SQLITE_OK/SQLITE_DONE globals —
        //    diagnostics MUST filter out unrelated globals & internal SSA/temp symbols!)
        let buggy_src = me_src.replace(
            "remaining_qty = o.qty - fill_qty,",
            "remaining_qty = o.qty - fill_qty - 1,",
        );
        assert_ne!(buggy_src, me_src, "buggy replacement must apply");
        let mut overlays = BTreeMap::new();
        let canon_me = std::fs::canonicalize(&me_path).unwrap();
        overlays.insert(canon_me.clone(), buggy_src.clone());
        let buggy_prog = taut_syntax::load_package_with_overlays(
            &canon_me,
            taut_syntax::LoadMode::Production,
            &BTreeMap::new(),
            &overlays,
        )
        .expect("load buggy overlay");
        let buggy_rep = taut_verify::check_program(&buggy_prog);
        assert!(!buggy_rep.ok, "off-by-one partial fill MUST fail verification");

        let cli_rendered: String = buggy_rep
            .diagnostics
            .iter()
            .map(|d| crate::format_rich_diagnostic_with_src(&canon_me.to_string_lossy(), &buggy_prog, d, Some(&buggy_src)))
            .collect::<Vec<_>>()
            .join("\n");

        // CLI must cite the failed source condition, explicit concrete-refutation verdict, and clean business variables
        assert!(
            cli_rendered.contains("= condition:")
                && cli_rendered.contains("= verdict: refuted (concrete counterexample found)")
                && cli_rendered.contains("= counterexample:")
                && cli_rendered.contains("fill_qty =")
                && cli_rendered.contains("o.qty ="),
            "CLI diagnostic missing condition/verdict/clean business vars:\n{}",
            cli_rendered
        );
        for noise in ["SQLITE_OK", "SQLITE_DONE", "__ssa_", "__dec_entry_", "__call_ret_", "o__qty", "len(fill_qty)", "result = 0"] {
            assert!(
                !cli_rendered.contains(noise),
                "CLI diagnostic leaked internal/unrelated symbol `{}`:\n{}",
                noise,
                cli_rendered
            );
        }

        // LSP must publish matching condition, verdict, and clean business variables
        let buggy_lsp_diags = run_lsp_diags(&me_uri, &buggy_src);
        assert!(!buggy_lsp_diags.is_empty(), "LSP must report buggy partial fill");
        let lsp_msgs: String = buggy_lsp_diags
            .iter()
            .filter_map(|d| d["message"].as_str())
            .collect::<Vec<_>>()
            .join("\n---\n");
        assert!(
            lsp_msgs.contains("condition:")
                && lsp_msgs.contains("verdict: refuted (concrete counterexample found)")
                && lsp_msgs.contains("Z3 counterexample:")
                && lsp_msgs.contains("fill_qty =")
                && lsp_msgs.contains("o.qty ="),
            "LSP diagnostic missing condition/verdict/clean business vars:\n{}",
            lsp_msgs
        );
        for noise in ["SQLITE_OK", "SQLITE_DONE", "__ssa_", "__dec_entry_", "__call_ret_", "o__qty", "len(fill_qty)", "result = 0"] {
            assert!(
                !lsp_msgs.contains(noise),
                "LSP diagnostic leaked internal/unrelated symbol `{}`:\n{}",
                noise,
                lsp_msgs
            );
        }

        // 3. Undetermined (fail-closed) obligation MUST be explicitly distinguished from concrete counterexample!
        let undet_src = r#"pub type NoZero = Float where self != 0.0
pub fn nonlinear_prod(x Float, y Float) NoZero
    requires x != 0.0 && y != 0.0
{
    x * y
}
"#;
        let undet_prog = taut_syntax::parse(undet_src).unwrap();
        let undet_rep = taut_verify::check_program(&undet_prog);
        assert!(!undet_rep.ok, "nonlinear float product refinement must fail closed");
        let undet_cli: String = undet_rep
            .diagnostics
            .iter()
            .map(|d| crate::format_rich_diagnostic_with_src("undet.taut", &undet_prog, d, Some(undet_src)))
            .collect::<Vec<_>>()
            .join("\n");
        // Note: Z3 may either find a concrete underflow counterexample (subnormal * subnormal == 0.0)
        // OR return `unknown` (undetermined). Check an explicitly unencodable call ensures (`V1005`) for
        // deterministic undetermined verdict verification!
        let undet_det_src = r#"pub fn unknown_oracle(x Int) Int { x + 1 }
pub fn check_undet(x Int) Int
    ensures result == unknown_oracle(x)
{
    x + 1
}
"#;
        let undet_det_prog = taut_syntax::parse(undet_det_src).unwrap();
        let undet_det_rep = taut_verify::check_program(&undet_det_prog);
        assert!(!undet_det_rep.ok && undet_det_rep.diagnostics.iter().any(|d| d.code == "V1005"));
        let undet_det_cli: String = undet_det_rep
            .diagnostics
            .iter()
            .map(|d| crate::format_rich_diagnostic_with_src("undet_det.taut", &undet_det_prog, d, Some(undet_det_src)))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            undet_det_cli.contains("= condition: result == unknown_oracle(x)")
                && undet_det_cli.contains("= verdict: undetermined (solver could not prove obligation")
                && !undet_det_cli.contains("= counterexample:"),
            "CLI undetermined diagnostic should clearly report undetermined without fake counterexample:\n{}",
            undet_det_cli
        );
        let undet_lsp = run_lsp_diags("file:///tmp/undet_det.taut", undet_det_src);
        let undet_lsp_msg = undet_lsp[0]["message"].as_str().unwrap_or("");
        assert!(
            undet_lsp_msg.contains("condition: result == unknown_oracle(x)")
                && undet_lsp_msg.contains("verdict: undetermined (solver could not prove obligation")
                && !undet_lsp_msg.contains("Z3 counterexample:"),
            "LSP undetermined diagnostic should clearly report undetermined without fake counterexample:\n{}",
            undet_lsp_msg
        );
        let _ = undet_cli;

        // 4. P2-2 regression: long multibyte UTF-8 (Chinese) condition (>140 bytes, byte 137 mid-char)
        //    MUST NOT panic in CLI or LSP snippet truncation!
        let cjk_src = r#"pub fn check_cjk(a Int, b Int) Int
    ensures result == a + b && a >= 0 && b >= 0 && a + b >= 0 && a + b + 1 >= 1 && a + b + 2 >= 2 && a + b + 3 >= 3 /* 中文超长契约条件截断边界测试：确保按字符而非按字节截断不会触发多字节字符中间切片 panic */
{
    a - b
}
"#;
        let cjk_prog = taut_syntax::parse(cjk_src).unwrap();
        let cjk_rep = taut_verify::check_program(&cjk_prog);
        assert!(!cjk_rep.ok);
        let cjk_cli: String = cjk_rep
            .diagnostics
            .iter()
            .map(|d| crate::format_rich_diagnostic_with_src("cjk.taut", &cjk_prog, d, Some(cjk_src)))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(cjk_cli.contains("= condition:"));
        // Also directly test `extract_span_snippet` on pure >150-char Chinese span
        let pure_cjk: String = "中文契约条件测试字符".repeat(20);
        let sn = crate::extract_span_snippet(
            &pure_cjk,
            taut_syntax::Span { start: 0, end: pure_cjk.len(), line: 1, col: 1, file_id: 0 },
        )
        .expect("pure CJK snippet must truncate safely");
        assert!(sn.ends_with("...") && sn.chars().count() == 140);
        let cjk_lsp = run_lsp_diags("file:///tmp/cjk_cond.taut", cjk_src);
        assert!(!cjk_lsp.is_empty());
    }

    #[test]
    fn lsp_workspace_symbol_disk_scan_expand_macro_and_verify_timing_codelens() {
        let tmp = std::env::temp_dir().join(format!(
            "taut_lsp_ws_expand_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let disk_file = tmp.join("unopened_module.taut");
        std::fs::write(
            &disk_file,
            "pub record UnopenedDiskMetric {\n    value Int\n}\npub pure fn disk_metric_score(v Int) Int { v + 1 }\n",
        )
        .unwrap();
        let open_file = tmp.join("open_main.taut");
        let open_src = r#"@derive(Eq, Hash)
pub record SamplePoint {
    x Int
    y Int
}

pub pure fn safe_double(x Int where 0 <= self && self <= 100) Int
    ensures result == x * 2
{
    x + x
}
"#;
        std::fs::write(&open_file, open_src).unwrap();

        let root_uri = path_to_uri(&tmp);
        let open_uri = path_to_uri(&open_file);

        let mut input = Vec::new();
        input.extend(frame(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": { "rootUri": root_uri }
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": open_uri, "languageId": "taut", "version": 1, "text": open_src } }
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "workspace/symbol",
            "params": { "query": "UnopenedDiskMetric" }
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/codeLens",
            "params": { "textDocument": { "uri": open_uri } }
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "taut/expandMacro",
            "params": { "textDocument": { "uri": open_uri }, "position": { "line": 1, "character": 0 } }
        })));
        input.extend(frame(&json!({ "jsonrpc": "2.0", "id": 5, "method": "shutdown", "params": null })));
        input.extend(frame(&json!({ "jsonrpc": "2.0", "method": "exit", "params": null })));

        let mut out = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut &input[..], &mut out));
        let msgs = read_all_messages(&out);

        let ws_syms = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            ws_syms.iter().any(|s| s["name"] == "UnopenedDiskMetric"),
            "workspace/symbol should discover unopened .taut files on disk, got: {:?}",
            ws_syms
        );

        let lenses = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            lenses.iter().any(|l| {
                l["command"]["title"].as_str().unwrap_or("").contains("Expand @derive(Eq, Hash)")
            }),
            "expected @derive Expand CodeLens, got: {:?}",
            lenses
        );
        assert!(
            lenses.iter().any(|l| {
                let t = l["command"]["title"].as_str().unwrap_or("");
                t.contains("proof") && t.contains("ms")
            }),
            "expected verification proof + timing CodeLens, got: {:?}",
            lenses
        );

        let expanded = &msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap()["result"];
        assert_eq!(expanded["name"], "SamplePoint");
        assert!(expanded["implCount"].as_u64().unwrap_or(0) >= 2);
        let text = expanded["expanded"].as_str().unwrap_or("");
        assert!(text.contains("impl SamplePoint : Eq"), "got: {}", text);
        assert!(text.contains("impl SamplePoint : Hash"), "got: {}", text);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lsp_e0216_quickfix_attr_dot_completion_and_exact_cross_file_attr_definition() {
        let tmp = std::env::temp_dir().join(format!("taut_lsp_attr_ux_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("acme")).unwrap();
        std::fs::create_dir_all(tmp.join("beta")).unwrap();
        std::fs::write(
            tmp.join("taut.toml"),
            "[package]\nname = \"lspdom\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        let http_path = tmp.join("acme/http.taut");
        let rpc_path = tmp.join("beta/rpc.taut");
        let main_path = tmp.join("main.taut");
        let bad_path = tmp.join("missing_imp.taut");
        std::fs::write(&http_path, "pub attr route(path Text)\n").unwrap();
        std::fs::write(&rpc_path, "\n\npub attr route(method Text)\n").unwrap();

        // File 1: aliased & dual-package attributes for completion + exact Go-to-Definition
        let main_src = r#"import std.nn.gpu as g
import lspdom.acme.http as http
import lspdom.beta.rpc as rpc

@http.route("/users")
pub fn h1() Int { 1 }

@rpc.route("users.list")
pub fn h2() Int { 2 }

@g.kernel
pub fn k() { }
"#;
        std::fs::write(&main_path, main_src).unwrap();

        // File 2: unimported `@gpu.kernel` -> must produce E0216 Quick Fix adding `import std.nn.gpu`!
        let bad_src = "// demo\n\n@gpu.kernel\npub fn k() { }\n";
        std::fs::write(&bad_path, bad_src).unwrap();

        let main_uri = path_to_uri(&main_path.canonicalize().unwrap());
        let bad_uri = path_to_uri(&bad_path.canonicalize().unwrap());

        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": main_uri, "languageId": "taut", "version": 1, "text": main_src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": bad_uri, "languageId": "taut", "version": 1, "text": bad_src } }
        })));
        // 1. E0216 Quick Fix on `@gpu.kernel` (line 2)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/codeAction",
            "params": {
                "textDocument": { "uri": bad_uri },
                "range": { "start": { "line": 2, "character": 0 }, "end": { "line": 2, "character": 11 } }
            }
        })));
        // 2. Go-to-Definition on `@http.route` (line 4, col 7) -> acme/http.taut line 0
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/definition",
            "params": { "textDocument": { "uri": main_uri }, "position": { "line": 4, "character": 7 } }
        })));
        // 3. Go-to-Definition on `@rpc.route` (line 7, col 6) -> beta/rpc.taut line 2
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/definition",
            "params": { "textDocument": { "uri": main_uri }, "position": { "line": 7, "character": 6 } }
        })));
        // 4. Completion right after `@g.` (line 10, col 3) -> suggests `kernel`, `graph`, `struct`
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 5, "method": "textDocument/completion",
            "params": { "textDocument": { "uri": main_uri }, "position": { "line": 10, "character": 3 } }
        })));
        // 5. Completion right after `@http.` (line 4, col 6) -> suggests `route`
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 6, "method": "textDocument/completion",
            "params": { "textDocument": { "uri": main_uri }, "position": { "line": 4, "character": 6 } }
        })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 7, "method": "shutdown", "params": null })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "exit", "params": null })));

        let mut out = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut &input[..], &mut out));
        let msgs = read_all_messages(&out);

        // Verify E0216 Quick Fix
        let acts = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            acts.iter().any(|a| {
                a["title"].as_str() == Some("Add `import std.nn.gpu`")
                    && a["edit"]["changes"][&bad_uri][0]["newText"]
                        .as_str()
                        .unwrap_or("")
                        .contains("import std.nn.gpu")
            }),
            "expected E0216 Quick Fix for `import std.nn.gpu`, got: {:?}",
            acts
        );

        // Verify exact cross-file Go-to-Definition distinguishes `@http.route` vs `@rpc.route`!
        let def_http = &msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"];
        assert!(
            def_http["uri"].as_str().unwrap_or("").ends_with("/acme/http.taut")
                && def_http["range"]["start"]["line"] == json!(0),
            "expected @http.route -> acme/http.taut:0, got: {:?}",
            def_http
        );
        let def_rpc = &msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap()["result"];
        assert!(
            def_rpc["uri"].as_str().unwrap_or("").ends_with("/beta/rpc.taut")
                && def_rpc["range"]["start"]["line"] == json!(2),
            "expected @rpc.route -> beta/rpc.taut:2, got: {:?}",
            def_rpc
        );

        // Verify `@g.` aliased attribute completion
        let comp_g = msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap()["result"]
            .as_array()
            .unwrap();
        let g_labels: Vec<&str> = comp_g.iter().filter_map(|c| c["label"].as_str()).collect();
        assert!(
            g_labels.contains(&"kernel") && g_labels.contains(&"graph") && g_labels.contains(&"struct"),
            "expected @g. to suggest kernel/graph/struct, got: {:?}",
            g_labels
        );

        // Verify `@http.` user module attribute completion
        let comp_http = msgs.iter().find(|m| m.get("id") == Some(&json!(6))).unwrap()["result"]
            .as_array()
            .unwrap();
        let h_labels: Vec<&str> = comp_http.iter().filter_map(|c| c["label"].as_str()).collect();
        assert!(
            h_labels.contains(&"route"),
            "expected @http. to suggest route, got: {:?}",
            h_labels
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lsp_cross_file_rename_implementation_and_call_hierarchy() {
        let tmp = std::env::temp_dir().join(format!(
            "taut_lsp_p2_polish_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let iface_file = tmp.join("iface.taut");
        let impl_file = tmp.join("worker.taut");
        let caller_file = tmp.join("main.taut");

        let iface_src = "pub interface Scorer {\n    fn score(self, x Int) Int\n}\n\npub pure fn helper_leaf(v Int) Int {\n    v + 1\n}\n";
        let impl_src = "import iface\n\npub record FastScorer { bias Int }\n\nimpl Scorer for FastScorer {\n    pub fn score(self, x Int) Int {\n        helper_leaf(x) + self.bias\n    }\n}\n";
        let caller_src = "import iface\nimport worker\n\npub fn run_pipeline(v Int) Int {\n    helper_leaf(v) * 2\n}\n";

        std::fs::write(&iface_file, iface_src).unwrap();
        std::fs::write(&impl_file, impl_src).unwrap();
        std::fs::write(&caller_file, caller_src).unwrap();

        let root_uri = path_to_uri(&tmp);
        let iface_uri = path_to_uri(&iface_file);
        let impl_uri = path_to_uri(&impl_file);

        // Open ONLY `iface.taut` (leaving `worker.taut` and `main.taut` UNOPENED on disk!)
        let mut input = Vec::new();
        for msg in [
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": { "rootUri": root_uri }
            }),
            json!({
                "jsonrpc": "2.0", "method": "textDocument/didOpen",
                "params": { "textDocument": { "uri": iface_uri, "text": iface_src } }
            }),
            // 1. Go-to-Implementation on `Scorer` -> must find `impl Scorer for FastScorer` in unopened `worker.taut`!
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "textDocument/implementation",
                "params": {
                    "textDocument": { "uri": iface_uri },
                    "position": { "line": 0, "character": 15 }
                }
            }),
            // 2. Cross-file workspace Rename of `helper_leaf` -> must edit ALL 3 files (open + unopened)!
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "textDocument/rename",
                "params": {
                    "textDocument": { "uri": iface_uri },
                    "position": { "line": 4, "character": 14 },
                    "newName": "helper_core"
                }
            }),
            // 3. Call Hierarchy: prepare on `helper_leaf`
            json!({
                "jsonrpc": "2.0", "id": 4, "method": "textDocument/prepareCallHierarchy",
                "params": {
                    "textDocument": { "uri": iface_uri },
                    "position": { "line": 4, "character": 14 }
                }
            }),
            // 4. Incoming calls to `helper_leaf` -> must find `score` in `worker.taut` AND `run_pipeline` in `main.taut`!
            json!({
                "jsonrpc": "2.0", "id": 5, "method": "callHierarchy/incomingCalls",
                "params": { "item": { "name": "helper_leaf", "uri": iface_uri } }
            }),
            // 5. Outgoing calls from `score` in `worker.taut` -> must find `helper_leaf`!
            json!({
                "jsonrpc": "2.0", "id": 6, "method": "callHierarchy/outgoingCalls",
                "params": { "item": { "name": "score", "uri": impl_uri } }
            }),
            json!({ "jsonrpc": "2.0", "id": 7, "method": "shutdown", "params": null }),
            json!({ "jsonrpc": "2.0", "method": "exit", "params": null }),
        ] {
            input.extend_from_slice(&frame(&msg));
        }

        let mut out = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut &input[..], &mut out));
        let msgs = read_all_messages(&out);

        // Verify initialize advertises implementationProvider & callHierarchyProvider
        let init_caps = &msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap()["result"]["capabilities"];
        assert_eq!(init_caps["implementationProvider"], json!(true));
        assert_eq!(init_caps["callHierarchyProvider"], json!(true));

        // 1. Go-to-Implementation
        let impls = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            impls.iter().any(|loc| loc["uri"].as_str().unwrap_or("").ends_with("/worker.taut")
                && loc["range"]["start"]["line"] == json!(4)),
            "expected impl Scorer for FastScorer in worker.taut:4, got: {:?}",
            impls
        );

        // 2. Cross-file Rename edits all 3 files
        let rename_changes = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"]["changes"]
            .as_object()
            .unwrap();
        assert!(
            rename_changes.len() == 3,
            "expected cross-file rename across all 3 workspace files, got {} files: {:?}",
            rename_changes.len(),
            rename_changes.keys().collect::<Vec<_>>()
        );

        // 3. prepareCallHierarchy
        let prep = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert_eq!(prep.len(), 1);
        assert_eq!(prep[0]["name"], json!("helper_leaf"));

        // 4. incomingCalls
        let inc = msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap()["result"]
            .as_array()
            .unwrap();
        let callers: Vec<&str> = inc.iter().filter_map(|c| c["from"]["name"].as_str()).collect();
        assert!(
            callers.contains(&"score") && callers.contains(&"run_pipeline"),
            "expected incoming callers score & run_pipeline, got: {:?}",
            callers
        );

        // 5. outgoingCalls
        let outg = msgs.iter().find(|m| m.get("id") == Some(&json!(6))).unwrap()["result"]
            .as_array()
            .unwrap();
        let callees: Vec<&str> = outg.iter().filter_map(|c| c["to"]["name"].as_str()).collect();
        assert!(
            callees.contains(&"helper_leaf"),
            "expected outgoing callee helper_leaf from score, got: {:?}",
            callees
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lsp_inferred_let_inlay_hints_debug_codelens_highlight_and_folding() {
        let src = r#"pub record Vec2 {
    x Int
    y Int
}

pub pure fn make_vec(a Int) Vec2 {
    Vec2 { x = a, y = a + 1 }
}

pub fn main() Int {
    let v = make_vec(20)
    let total = v.x + v.y
    total
}
"#;
        let uri = "file:///tmp/taut_lsp_p3a_features.taut";
        let reqs = vec![
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
            json!({
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "textDocument/inlayHint",
                "params": { "textDocument": { "uri": uri } }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "textDocument/codeLens",
                "params": { "textDocument": { "uri": uri } }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "textDocument/documentHighlight",
                "params": { "textDocument": { "uri": uri }, "position": { "line": 10, "character": 8 } }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "textDocument/foldingRange",
                "params": { "textDocument": { "uri": uri } }
            }),
            json!({ "jsonrpc": "2.0", "id": 6, "method": "shutdown" }),
            json!({ "jsonrpc": "2.0", "method": "exit" }),
        ];
        let mut input = Vec::new();
        for msg in &reqs {
            input.extend_from_slice(&frame(msg));
        }
        let mut out = Vec::new();
        let mut server = LspServer::new();
        assert!(server.run_loop(&mut &input[..], &mut out));
        let msgs = read_all_messages(&out);
        let init_caps = &msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap()["result"]["capabilities"];
        assert_eq!(init_caps["documentHighlightProvider"], json!(true));
        assert_eq!(init_caps["foldingRangeProvider"], json!(true));

        let hints = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            hints.iter().any(|h| h["label"] == json!(": Vec2")),
            "expected inferred `: Vec2` let inlay hint, got: {:?}",
            hints
        );
        assert!(
            hints.iter().any(|h| h["label"] == json!(": Int")),
            "expected inferred `: Int` let inlay hint, got: {:?}",
            hints
        );

        let lenses = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            lenses.iter().any(|l| l["command"]["command"] == json!("taut.debugFile")),
            "expected Debug CodeLens on main(), got: {:?}",
            lenses
        );

        let highlights = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            highlights.len() >= 3,
            "expected >=3 highlights for `v` (decl + v.x + v.y), got: {:?}",
            highlights
        );

        let folds = msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            folds.len() >= 3,
            "expected >=3 folding ranges (Vec2, make_vec, main), got: {:?}",
            folds
        );
    }
}
