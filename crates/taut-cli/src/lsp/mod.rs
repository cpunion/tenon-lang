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
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use taut_syntax::Program;
use taut_verify::{CheckReport, IncrementalDb};

mod actions;
mod analysis;
mod format;
mod hints;
mod nav;
mod protocol;
#[cfg(test)]
mod tests;

use protocol::{read_lsp_message, uri_to_path, write_lsp_message};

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

}
