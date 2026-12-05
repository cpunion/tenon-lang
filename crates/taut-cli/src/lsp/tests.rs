use super::protocol::{path_to_uri, read_lsp_message};
use super::*;
use serde_json::{Value, json};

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

    #[test]
    fn lsp_semantic_index_authoritative_inlay_hints_for_generics_and_methods() {
        let src = r#"pub record Boxed[T] {
    value T
}

pub pure fn wrap[T](x T) Boxed[T] {
    Boxed { value = x }
}

impl Boxed[Int] {
    pub pure fn doubled(self) Int {
        let twice = self.value + self.value
        twice
    }
}

pub fn demo() Int {
    let b = wrap(21)
    let d = b.doubled()
    d
}
"#;
        let uri = "file:///tmp/taut_lsp_semantic_inlay_test.taut";
        let mut input = Vec::new();
        input.extend(frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
        input.extend(frame(&json!({ "jsonrpc": "2.0", "method": "initialized", "params": {} })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": { "uri": uri },
                "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 22, "character": 0 } }
            }
        })));
        input.extend(frame(&json!({ "jsonrpc": "2.0", "id": 99, "method": "shutdown" })));
        input.extend(frame(&json!({ "jsonrpc": "2.0", "method": "exit" })));

        let mut out = Vec::new();
        let mut srv = LspServer::new();
        assert!(srv.run_loop(&mut input.as_slice(), &mut out));
        let msgs = read_all_messages(&out);

        let hints = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            hints.iter().any(|h| h["label"] == json!(": Boxed[Int]")),
            "expected authoritative SemanticIndex inlay `: Boxed[Int]` for generic `wrap(21)`, got: {:?}",
            hints
        );
        assert!(
            hints.iter().any(|h| h["label"] == json!(": Int") && h["position"]["line"] == json!(10)),
            "expected authoritative SemanticIndex inlay `: Int` inside impl method `doubled`, got: {:?}",
            hints
        );
        assert!(
            hints.iter().any(|h| h["label"] == json!(": Int") && h["position"]["line"] == json!(17)),
            "expected authoritative SemanticIndex inlay `: Int` for method call `b.doubled()`, got: {:?}",
            hints
        );
    }

    #[test]
    fn lsp_semantic_index_resolves_generic_receiver_hover_definition_and_completion() {
        let src = r#"pub record Boxed[T] {
    value T
}

pub pure fn wrap[T](x T) Boxed[T] {
    Boxed { value = x }
}

impl Boxed[Text] {
    pub pure fn describe(self) Text {
        self.value
    }
}

impl Boxed[Int] {
    pub pure fn describe(self) Int {
        self.value * 2
    }
}

pub fn demo() Int {
    let b = wrap(21)
    let v = b.value
    let d = b.describe()
    v + d
}
"#;
        // Edited buffer where the user just typed `b.` mid-edit (transient syntax error)
        let edited_with_dot = src.replace("    v + d\n", "    b.\n");
        let uri = "file:///tmp/taut_lsp_semantic_nav_test.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "initialized", "params": {} })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        // 1. Hover on local `b` (line 22: `    let v = b.value`, col 12) -> `b: Boxed[Int]`
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 22, "character": 12 } }
        })));
        // 2. Hover on `b.describe` (line 23: `    let d = b.describe()`, col 16) -> MUST resolve `Boxed[Int].describe` (NOT `Boxed[Text].describe`!)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 23, "character": 16 } }
        })));
        // 3. Go-to-definition on `b.describe` (line 23, col 16) -> line 15 (`impl Boxed[Int]`, NOT line 9 `impl Boxed[Text]`)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/definition",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 23, "character": 16 } }
        })));
        // 4. Go-to-definition on `b.value` (line 22, col 15) -> line 1 (`value T` in `Boxed[T]`)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 5, "method": "textDocument/definition",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 22, "character": 15 } }
        })));
        // 5. Simulate live typing `b.` via didChange + completion at line 24, col 6 (after `    b.`)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": uri, "version": 2 },
                "contentChanges": [{ "text": edited_with_dot }]
            }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 6, "method": "textDocument/completion",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 24, "character": 6 } }
        })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 99, "method": "shutdown" })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "exit" })));

        let mut out = Vec::new();
        let mut srv = LspServer::new();
        assert!(srv.run_loop(&mut input.as_slice(), &mut out));
        let msgs = read_all_messages(&out);

        // Check 1: Hover on local `b` reports `b: Boxed[Int]`
        let h_local = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"]["contents"]["value"]
            .as_str()
            .unwrap();
        assert!(
            h_local.contains("b: Boxed[Int]"),
            "expected local hover `b: Boxed[Int]`, got: {}",
            h_local
        );

        // Check 2: Hover on `b.describe` disambiguates `impl Boxed[Int]` over `impl Boxed[Text]`!
        let h_method = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"]["contents"]["value"]
            .as_str()
            .unwrap();
        assert!(
            h_method.contains("Boxed[Int]") && h_method.contains("describe(self) Int"),
            "expected specialized `Boxed[Int]` hover for `b.describe`, got: {}",
            h_method
        );

        // Check 3: Go-to-definition on `b.describe` jumps to `impl Boxed[Int]` (line 15), NOT `impl Boxed[Text]` (line 9)!
        let def_method = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap()["result"].clone();
        assert_eq!(
            def_method["range"]["start"]["line"],
            json!(15),
            "expected definition of `b.describe` at line 15 (Boxed[Int]), got: {:?}",
            def_method
        );

        // Check 4: Go-to-definition on `b.value` jumps to field `value T` (line 1)
        let def_field = msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap()["result"].clone();
        assert_eq!(
            def_field["range"]["start"]["line"],
            json!(1),
            "expected definition of `b.value` at line 1, got: {:?}",
            def_field
        );

        // Check 5: `.` completion after live `b.` includes BOTH `value` field and `Boxed[Int]`'s `describe` (NOT `Boxed[Text]`!)
        let comps = msgs.iter().find(|m| m.get("id") == Some(&json!(6))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            comps.iter().any(|c| c["label"] == json!("value")),
            "expected field `value` in `b.` completion, got: {:?}",
            comps
        );
        assert!(
            comps.iter().any(|c| {
                c["label"] == json!("describe")
                    && c["detail"].as_str().unwrap_or("").contains("Int")
            }),
            "expected specialized `Boxed[Int]` method `describe(self) Int` in `b.` completion, got: {:?}",
            comps
        );
    }

    #[test]
    fn lsp_parser_recovery_chained_receiver_and_scoped_local_refactor() {
        let src = r#"pub record Boxed[T] {
    value T
}

pub pure fn wrap[T](x T) Boxed[T] {
    Boxed { value = x }
}

impl Boxed[Text] {
    pub pure fn describe(self) Text {
        self.value
    }
}

impl Boxed[Int] {
    pub pure fn describe(self) Int {
        self.value * 2
    }
}

pub fn first() Int {
    let val = wrap(21).describe()
    let total = val + 1
    total
}

pub fn second() Int {
    let val = 99
    val
}
"#;
        // Brand-new document opened DIRECTLY with incomplete `wrap(21).` (NO prior valid snapshot!)
        // Proves parser recovery + live SemanticIndex work without needing a previous clean parse!
        let incomplete_src = r#"pub record Boxed[T] {
    value T
}

pub pure fn wrap[T](x T) Boxed[T] {
    Boxed { value = x }
}

impl Boxed[Text] {
    pub pure fn describe(self) Text {
        self.value
    }
}

impl Boxed[Int] {
    pub pure fn describe(self) Int {
        self.value * 2
    }
}

pub fn live_edit() Int {
    wrap(21).
    0
}
"#;
        let uri = "file:///tmp/taut_lsp_chained_scoped.taut";
        let uri_live = "file:///tmp/taut_lsp_live_recovery.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "initialized", "params": {} })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        // 1. Chained hover on `wrap(21).describe()` (line 21, col 25 -> `describe`)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 21, "character": 25 } }
        })));
        // 2. Chained go-to-definition on `wrap(21).describe()` -> line 15 (`impl Boxed[Int]`)
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/definition",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 21, "character": 25 } }
        })));
        // 3. Scoped local go-to-definition on `val` in `first()` (line 22: `    let total = val + 1`, col 17) -> line 21
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/definition",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 22, "character": 17 } }
        })));
        // 4. Scoped local references on `val` in `first()` -> ONLY 2 refs (lines 21, 22), NOT `second()`'s `val` (lines 27, 28)!
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 5, "method": "textDocument/references",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 22, "character": 17 } }
        })));
        // 5. Scoped local rename on `val` in `first()` -> ONLY edits lines 21 & 22!
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 6, "method": "textDocument/rename",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 22, "character": 17 }, "newName": "doubled_val" }
        })));
        // 6. Open brand-new document with incomplete `wrap(21).` -> parser recovery + live `.` completion!
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri_live, "languageId": "taut", "version": 1, "text": incomplete_src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 7, "method": "textDocument/completion",
            "params": { "textDocument": { "uri": uri_live }, "position": { "line": 21, "character": 13 } }
        })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "id": 99, "method": "shutdown" })));
        input.extend_from_slice(&frame(&json!({ "jsonrpc": "2.0", "method": "exit" })));

        let mut out = Vec::new();
        let mut srv = LspServer::new();
        assert!(srv.run_loop(&mut input.as_slice(), &mut out));
        let msgs = read_all_messages(&out);

        let h_chain = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap()["result"]["contents"]["value"]
            .as_str()
            .unwrap();
        assert!(
            h_chain.contains("Boxed[Int]") && h_chain.contains("describe(self) Int"),
            "expected chained hover `Boxed[Int].describe`, got: {}",
            h_chain
        );

        let def_chain = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap()["result"].clone();
        assert_eq!(
            def_chain["range"]["start"]["line"],
            json!(15),
            "expected chained definition at line 15 (`impl Boxed[Int]`), got: {:?}",
            def_chain
        );

        let def_local = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap()["result"].clone();
        assert_eq!(
            def_local["range"]["start"]["line"],
            json!(21),
            "expected local `val` definition at line 21, got: {:?}",
            def_local
        );

        let refs = msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap()["result"]
            .as_array()
            .unwrap();
        let ref_lines: Vec<u64> = refs
            .iter()
            .filter_map(|r| r["range"]["start"]["line"].as_u64())
            .collect();
        assert_eq!(
            ref_lines,
            vec![21, 22],
            "scoped local references MUST isolate `first()`'s `val` from `second()`'s `val`, got: {:?}",
            refs
        );

        let ren_edits = msgs.iter().find(|m| m.get("id") == Some(&json!(6))).unwrap()["result"]["changes"][uri]
            .as_array()
            .unwrap();
        let ren_lines: Vec<u64> = ren_edits
            .iter()
            .filter_map(|e| e["range"]["start"]["line"].as_u64())
            .collect();
        assert_eq!(
            ren_lines,
            vec![21, 22],
            "scoped local rename MUST only edit `first()`'s `val`, got: {:?}",
            ren_edits
        );

        let live_comps = msgs.iter().find(|m| m.get("id") == Some(&json!(7))).unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            live_comps.iter().any(|c| c["label"] == json!("value")),
            "expected recovered `wrap(21).` completion to include `value`, got: {:?}",
            live_comps
        );
        assert!(
            live_comps.iter().any(|c| {
                c["label"] == json!("describe")
                    && c["detail"].as_str().unwrap_or("").contains("Int")
            }),
            "expected recovered `wrap(21).` completion to include `Boxed[Int].describe`, got: {:?}",
            live_comps
        );
    }

    #[test]
    fn lsp_counterexample_is_sanitized_and_attached_as_structured_data() {
        let src = r#"pub record BoundedWindow {
    lo Int
    hi Int
    where lo <= hi
}

pub fn widen_bad(inout w BoundedWindow, delta Int) {
    mutate w {
        w.lo = w.lo + delta
    }
}
"#;
        let uri = "file:///tmp/taut_lsp_cex_sanitized.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": null
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "exit", "params": null
        })));

        let mut out = Vec::new();
        let mut srv = LspServer::new();
        assert!(srv.run_loop(&mut input.as_slice(), &mut out));
        let msgs = read_all_messages(&out);

        let diag_notif = msgs
            .iter()
            .find(|m| m.get("method") == Some(&json!("textDocument/publishDiagnostics")))
            .expect("publishDiagnostics");
        let diags = diag_notif["params"]["diagnostics"].as_array().unwrap();
        assert!(!diags.is_empty(), "expected record invariant failure diagnostic");

        let d = &diags[0];
        let msg = d["message"].as_str().unwrap();
        assert!(
            msg.contains("Z3 counterexample:"),
            "expected concrete counterexample in LSP diagnostic message, got: {}",
            msg
        );
        for banned in ["__ssa_", "__len__", "__up_", "__sh_"] {
            assert!(
                !msg.contains(banned),
                "internal SSA token `{}` leaked into LSP diagnostic: {}",
                banned,
                msg
            );
        }
        let ce_obj = d["data"]["counterexample"]
            .as_object()
            .expect("expected structured data.counterexample object on LSP diagnostic");
        assert!(
            !ce_obj.is_empty(),
            "expected non-empty structured counterexample map, got: {:?}",
            d
        );
        for key in ce_obj.keys() {
            assert!(
                !key.starts_with("__"),
                "internal key `{}` leaked into structured counterexample: {:?}",
                key,
                ce_obj
            );
        }
    }

    #[test]
    fn lsp_zero_annotation_countdown_loop_shows_bounds_nsw_and_hover_summary() {
        let src = r#"pub fn sum_reverse(xs List[Int]) Int {
    var acc = 0
    var i = len(xs) - 1
    while i >= 0 {
        acc = acc + xs[i]
        i -= 1
    }
    acc
}
"#;
        let uri = "file:///tmp/taut_lsp_zero_annot_countdown.taut";
        let mut input = Vec::new();
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "taut", "version": 1, "text": src } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 0, "character": 8 } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/inlayHint",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/codeLens",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "id": 5, "method": "shutdown", "params": null
        })));
        input.extend_from_slice(&frame(&json!({
            "jsonrpc": "2.0", "method": "exit", "params": null
        })));

        let mut out = Vec::new();
        let mut srv = LspServer::new();
        assert!(srv.run_loop(&mut input.as_slice(), &mut out));
        let msgs = read_all_messages(&out);

        let diag_notif = msgs
            .iter()
            .find(|m| m.get("method") == Some(&json!("textDocument/publishDiagnostics")))
            .expect("publishDiagnostics");
        assert!(
            diag_notif["params"]["diagnostics"].as_array().unwrap().is_empty(),
            "expected zero diagnostics on valid zero-annotation countdown loop, got: {:?}",
            diag_notif
        );

        let hover_md = msgs
            .iter()
            .find(|m| m.get("id") == Some(&json!(2)))
            .unwrap()["result"]["contents"]["value"]
            .as_str()
            .unwrap();
        assert!(
            hover_md.contains("Auto-proved (zero annotation)")
                && hover_md.contains("bounds check"),
            "expected zero-annotation auto-proved bounds summary in hover, got:\n{}",
            hover_md
        );

        let hints = msgs
            .iter()
            .find(|m| m.get("id") == Some(&json!(3)))
            .unwrap()["result"]
            .as_array()
            .unwrap();
        let fn_hint = hints
            .iter()
            .find(|h| h["position"]["line"] == json!(0))
            .expect("expected function-line inlay hint");
        let hint_lbl = fn_hint["label"].as_str().unwrap();
        assert!(
            hint_lbl.contains("bounds") && hint_lbl.contains("nsw"),
            "expected bounds + nsw badges on countdown loop inlay hint, got: {}",
            hint_lbl
        );

        let lenses = msgs
            .iter()
            .find(|m| m.get("id") == Some(&json!(4)))
            .unwrap()["result"]
            .as_array()
            .unwrap();
        assert!(
            lenses.iter().any(|l| {
                let t = l["command"]["title"].as_str().unwrap_or("");
                t.contains("bounds check") && t.contains("nsw")
            }),
            "expected bounds + nsw code lens on countdown loop, got: {:?}",
            lenses
        );
    }
