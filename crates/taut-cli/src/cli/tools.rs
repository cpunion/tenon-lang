use super::common::load_and_parse;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use taut_syntax::Item;

pub(crate) fn cmd_new(args: &[String]) -> ExitCode {
    let mut name_opt: Option<&str> = None;
    let mut template = "cli";
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--template" | "-t" if i + 1 < args.len() => {
                template = args[i + 1].as_str();
                i += 2;
            }
            "--web" => {
                template = "web";
                i += 1;
            }
            "--lib" => {
                template = "lib";
                i += 1;
            }
            "--cli" => {
                template = "cli";
                i += 1;
            }
            "--gpui" => {
                template = "gpui";
                i += 1;
            }
            "--openui-web" => {
                template = "openui-web";
                i += 1;
            }
            "--tui" => {
                template = "tui";
                i += 1;
            }
            "--gpu" => {
                template = "gpu";
                i += 1;
            }
            s if !s.starts_with('-') && name_opt.is_none() => {
                name_opt = Some(s);
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(name) = name_opt else {
        eprintln!("usage: taut new <project_dir> [--template cli|lib|web|gpui|openui-web|tui|gpu]");
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(name);
    let pkg_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("taut_app");
    if let Err(e) = fs::create_dir_all(&dir) {
        eprintln!("failed to create `{}`: {}", dir.display(), e);
        return ExitCode::from(1);
    }
    let manifest = format!(
        "[package]\nname = \"{}\"\nversion = \"0.1.0\"\n",
        pkg_name
    );
    let _ = fs::write(dir.join("taut.toml"), manifest);
    match template {
        "lib" => {
            let lib_src = format!(
                "// {} — Verified Taut Library\n\npub type Positive = Int where self > 0\n\npub pure fn add_pos(a Positive, b Positive) Positive {{\n    a + b\n}}\n",
                pkg_name
            );
            let test_src = "@test fn test_add_pos() {\n    assert add_pos(2, 3) == 5\n}\n";
            let _ = fs::write(dir.join("lib.taut"), lib_src);
            let _ = fs::write(dir.join("lib_test.taut"), test_src);
        }
        "web" => {
            let web_src = format!(
                "// {} — Taut Web Service\nimport \"std/web/app.taut\"\n\n@web.get(\"/health\")\npub pure fn health(ctx Context) HttpResponse {{\n    ctx.ok(\"ok\")\n}}\n\ngen!(mount_annotated_routes())\n\npub fn main() Int {{\n    let app = mount_routes(web_app_new())\n    let h = app.into_handler()\n    let req = HttpRequest {{ method = \"GET\", target = \"/health\", path = \"/health\", query = \"\", headers = [], body = \"\", keep_alive = true }}\n    h(req).status\n}}\n",
                pkg_name
            );
            let test_src = "@test fn test_health() {\n    assert main() == 200\n}\n";
            let _ = fs::write(dir.join("main.taut"), web_src);
            let _ = fs::write(dir.join("main_test.taut"), test_src);
        }
        "gpui" => {
            let gpui_src = format!(
                "// {} — Native Apple Silicon Metal Desktop App (`taut-gpui`)\n// Build & run:\n//   taut build --c-src std/gpu/window/metal_window.m -o target/{} main.taut && ./target/{}\nimport \"std/core/types.taut\"\nimport \"std/ui/vdom.taut\"\nimport \"std/ui/openui.taut\"\nimport \"std/ui/layout.taut\"\nimport \"std/ui/scene.taut\"\nimport \"std/gpu/window/window.taut\"\n\npure fn push_q(inout buf List[Float32], q GpuQuad) {{\n    buf = push(buf, q.x)\n    buf = push(buf, q.y)\n    buf = push(buf, q.w)\n    buf = push(buf, q.h)\n    buf = push(buf, q.r)\n    buf = push(buf, q.g)\n    buf = push(buf, q.b)\n    buf = push(buf, q.a)\n    buf = push(buf, q.radius)\n    buf = push(buf, q.border_w)\n    buf = push(buf, q.br)\n    buf = push(buf, q.bg)\n}}\n\npub fn main() Int {{\n    let src = \"root = Card([hdr, row])\\nhdr = Header(\\\"{}\\\", \\\"Native Metal GPUI + R8 Glyph Atlas\\\")\\nrow = Row([m1, m2])\\nm1 = Metric(\\\"FPS\\\", \\\"120Hz\\\", \\\"VSync\\\")\\nm2 = Metric(\\\"Leaks\\\", \\\"0\\\", \\\"Perceus\\\")\\n\"\n    let doc = openui_parse_stream(src, true)\n    let vdom = openui_to_vdom(doc, ui_store_new())\n    let boxes = layout_vdom(vdom, 760.0, 440.0)\n    let scene = layout_to_scene(boxes, 760, 440)\n    let smoke = sys_env(\"TAUT_GUI_SMOKE\") == \"1\"\n    if !win_open(\"{}\", 760, 440, smoke) {{ return 1 }}\n    var qf List[Float32] = []\n    var i = 0\n    while i < len(scene.quads) {{\n        push_q(qf, scene.quads[i])\n        i += 1\n    }}\n    win_begin_text()\n    win_draw_text(\"{} — Ready on \" ++ win_gpu_name(), 32, 24, 18, true, 248, 250, 252)\n    if smoke {{\n        let _ = win_save_png(qf, len(scene.quads), 11, 17, 32, \"/tmp/{}_preview.png\")\n        return 0\n    }}\n    let _ = win_present(qf, len(scene.quads), 11, 17, 32)\n    var running = true\n    while running {{\n        let ev = win_poll_event(16)\n        if ev.kind == 3 || (ev.kind == 1 && (ev.a == 27 || ev.a == 113)) {{ running = false }}\n    }}\n    0\n}}\n",
                pkg_name, pkg_name, pkg_name, pkg_name, pkg_name, pkg_name, pkg_name
            );
            let _ = fs::write(dir.join("main.taut"), gpui_src);
        }
        "openui-web" => {
            let wasm_src = format!(
                "// {} — OpenUI + Wasm32 Surgical VDOM Kernel\n// Build:\n//   taut build --target wasm32 --emit-mjs dist/app.mjs -o dist/app.wasm main.taut\nimport \"std/core/types.taut\"\nimport \"std/ui/vdom.taut\"\nimport \"std/ui/openui.taut\"\n\n@ffi.export\npub pure fn render_openui_html(src Text, value Text) Text {{\n    let doc = openui_parse_stream(src, true)\n    let store = ui_store_set(ui_store_new(), \"val\", value)\n    vnode_to_html(openui_to_vdom(doc, store))\n}}\n\n@ffi.export\npub pure fn diff_openui_json(src Text, old_val Text, new_val Text) Text {{\n    let doc = openui_parse_stream(src, true)\n    let t1 = openui_to_vdom(doc, ui_store_set(ui_store_new(), \"val\", old_val))\n    let t2 = openui_to_vdom(doc, ui_store_set(ui_store_new(), \"val\", new_val))\n    patches_to_json(diff_vdom(t1, t2))\n}}\n\npub fn main() Int {{ 0 }}\n",
                pkg_name
            );
            let html_src = format!(
                "<!doctype html>\n<html><head><meta charset=\"utf-8\"/><title>{} — Taut OpenUI Web</title></head>\n<body style=\"background:#0b1120;color:#e2e8f0;font-family:system-ui;padding:24px\">\n<h1>{} (Taut Wasm32 OpenUI)</h1>\n<div id=\"app\">Build with <code>taut build --target wasm32 --emit-mjs dist/app.mjs -o dist/app.wasm main.taut</code></div>\n<script type=\"module\">\nimport {{ loadTautWasm }} from './dist/app.mjs';\nconst api = await loadTautWasm(await (await fetch('./dist/app.wasm')).arrayBuffer());\nconst src = 'root = Card([hdr, m1])\\nhdr = Header(\"{}\", \"Wasm32 ESM Bridge\")\\nm1 = Metric(\"Live\", $val, \"+100%\")\\n';\ndocument.getElementById('app').innerHTML = api.render_openui_html(src, '42');\n</script>\n</body></html>\n",
                pkg_name, pkg_name, pkg_name
            );
            let _ = fs::write(dir.join("main.taut"), wasm_src);
            let _ = fs::write(dir.join("index.html"), html_src);
        }
        "tui" => {
            let tui_src = format!(
                "// {} — Verified Double-Buffered ANSI TUI App\nimport \"std/core/types.taut\"\nimport \"std/ui/vdom.taut\"\nimport \"std/ui/openui.taut\"\nimport \"std/ui/tui.taut\"\n\npub fn main() Int {{\n    let src = \"root = Card([hdr, row])\\nhdr = Header(\\\"{}\\\", \\\"OpenUI -> VDOM -> Double-Buffered TUI\\\")\\nrow = Row([m1, m2])\\nm1 = Metric(\\\"Status\\\", $status, \\\"OK\\\")\\nm2 = Metric(\\\"Leaks\\\", \\\"0\\\", \\\"Perceus\\\")\\n\"\n    let doc = openui_parse_stream(src, true)\n    let b1 = render_vdom_to_tui(openui_to_vdom(doc, ui_store_set(ui_store_new(), \"status\", \"BOOT\")), 64, 14)\n    let b2 = render_vdom_to_tui(openui_to_vdom(doc, ui_store_set(ui_store_new(), \"status\", \"LIVE\")), 64, 14)\n    let diff = tui_diff_ansi(b1, b2)\n    println(tui_buffer_to_plain_text(b2))\n    println(\"ANSI minimal diff bytes = \" ++ int_to_text(len(diff)))\n    0\n}}\n",
                pkg_name, pkg_name
            );
            let test_src = "@test fn test_tui_main() {\n    assert main() == 0\n}\n";
            let _ = fs::write(dir.join("main.taut"), tui_src);
            let _ = fs::write(dir.join("main_test.taut"), test_src);
        }
        "gpu" => {
            let gpu_src = format!(
                "// {} — Single-Source Declarative GPU Compute App (`@gpu.kernel` + `@gpu.graph`)\n// Emit MSL + WGSL + Browser WebGPU ESM:\n//   taut build --emit-msl dist/kernels.metal --emit-wgsl dist/kernels.wgsl --emit-webgpu dist/gpu.mjs -o target/{} main.taut\n\n@gpu.struct\npub record ScaleParams {{\n    n    UInt32\n    gain Float32\n}}\n\n@gpu.kernel(\"elementwise\")\npub pure fn scale_bias(x List[Float32], bias List[Float32], inout out List[Float32], total UInt32) {{\n    let i = gpu_global_id_x() as Int\n    if i < (total as Int) {{\n        out[i] = x[i] + bias[i]\n    }}\n}}\n\n@gpu.kernel(\"elementwise\")\npub pure fn relu_clamp(x List[Float32], inout out List[Float32], total UInt32) {{\n    let i = gpu_global_id_x() as Int\n    if i < (total as Int) {{\n        let v = x[i]\n        out[i] = if v > (0.0 as Float32) {{ v }} else {{ 0.0 as Float32 }}\n    }}\n}}\n\n@gpu.graph\npub pure fn fused_pipeline(x List[Float32], bias List[Float32], total UInt32) List[Float32] {{\n    var biased List[Float32] = list_filled(16, 0.0 as Float32)\n    var out List[Float32] = list_filled(16, 0.0 as Float32)\n    scale_bias(x, bias, biased, total)\n    relu_clamp(biased, out, total)\n    out\n}}\n\npub fn main() Int {{\n    let _ = sys_write_stdout(\"{}: verified @gpu.kernel (E0842/E0843) & fused @gpu.graph ready for MSL/WGSL/WebGPU!\\n\")\n    0\n}}\n",
                pkg_name, pkg_name, pkg_name
            );
            let test_src = "@test fn test_gpu_main() {\n    assert main() == 0\n}\n";
            let _ = fs::write(dir.join("main.taut"), gpu_src);
            let _ = fs::write(dir.join("main_test.taut"), test_src);
        }
        "cli" => {
            let cli_src = format!(
                "// {} — Verified Taut CLI Application\n\npub type Range[LO Int, HI Int] = Int where self >= LO && self <= HI\n\npub pure fn clamp_score(x Range[0, 100]) Range[0, 200] {{\n    x * 2\n}}\n\npub fn main() Int {{\n    clamp_score(21)\n}}\n",
                pkg_name
            );
            let test_src = "@test fn test_clamp_score() {\n    assert clamp_score(21) == 42\n}\n";
            let _ = fs::write(dir.join("main.taut"), cli_src);
            let _ = fs::write(dir.join("main_test.taut"), test_src);
        }
        other => {
            eprintln!("unknown template `{}` (expected cli|lib|web|gpui|openui-web|tui|gpu)", other);
            return ExitCode::from(2);
        }
    }
    println!("Created Taut `{}` project -> `{}`", template, dir.display());
    ExitCode::SUCCESS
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

    let mut md = format!("# Taut API Reference — `{}`\n\n", target);
    let mut html_items = String::new();
    let mut count = 0usize;
    for item in &prog.items {
        let fid = match item {
            Item::TypeAlias(d) => d.span.file_id,
            Item::Record(d) => d.span.file_id,
            Item::Enum(d) => d.span.file_id,
            Item::Interface(d) => d.span.file_id,
            Item::Fn(d) => d.span.file_id,
            _ => 0,
        };
        if let Some(tfid) = target_fid {
            if fid != tfid {
                continue;
            }
        }
        match item {
            Item::TypeAlias(ta) if ta.is_pub => {
                count += 1;
                let sig = format!("pub type {} = {}", ta.name, ta.base.display_name());
                md.push_str(&format!("### `{}`\n\n", sig));
                html_items.push_str(&format!("<section class='item'><h3><code>{}</code></h3><span class='badge'>type</span></section>\n", sig));
            }
            Item::Record(r) if r.is_pub => {
                count += 1;
                md.push_str(&format!("### `pub record {}`\n", r.name));
                let mut fields_html = String::new();
                for fl in &r.fields {
                    md.push_str(&format!("- `{}`: `{}`\n", fl.name, fl.ty.display_name()));
                    fields_html.push_str(&format!("<li><code>{}</code>: <code>{}</code></li>", fl.name, fl.ty.display_name()));
                }
                md.push('\n');
                html_items.push_str(&format!("<section class='item'><h3><code>pub record {}</code></h3><span class='badge'>record</span><ul>{}</ul></section>\n", r.name, fields_html));
            }
            Item::Enum(e) if e.is_pub => {
                count += 1;
                let vars: Vec<String> = e.variants.iter().map(|v| v.name.clone()).collect();
                md.push_str(&format!("### `pub enum {}`\nVariants: `{}`\n\n", e.name, vars.join(" | ")));
                html_items.push_str(&format!("<section class='item'><h3><code>pub enum {}</code></h3><span class='badge'>enum</span><p>Variants: <code>{}</code></p></section>\n", e.name, vars.join(" | ")));
            }
            Item::Interface(iface) if iface.is_pub => {
                count += 1;
                md.push_str(&format!("### `pub interface {}`\n\n", iface.name));
                html_items.push_str(&format!("<section class='item'><h3><code>pub interface {}</code></h3><span class='badge'>interface</span></section>\n", iface.name));
            }
            Item::Fn(f) if f.is_pub && !f.is_test => {
                count += 1;
                let ps: Vec<String> = f.params.iter().map(|p| format!("{} {}", p.name, p.ty.display_name())).collect();
                let rt = f.ret_ty.as_ref().map(|t| format!(" {}", t.display_name())).unwrap_or_default();
                let effs = f.declared_effects();
                let eff_str = if effs.is_empty() { String::new() } else { format!(" / {}", effs.join(", ")) };
                let prefix = if f.is_pure { "pub pure fn" } else if f.is_async { "pub async fn" } else { "pub fn" };
                let sig = format!("{} {}({}){}{}", prefix, f.name, ps.join(", "), rt, eff_str);
                md.push_str(&format!("### `{}`\n\n", sig));
                html_items.push_str(&format!("<section class='item'><h3><code>{}</code></h3><span class='badge'>fn</span></section>\n", sig));
            }
            _ => {}
        }
    }
    if format == "md" || format == "both" {
        let _ = fs::write(out_dir.join("API.md"), &md);
    }
    if format == "html" || format == "both" {
        let html = format!(
            "<!doctype html><html><head><meta charset='utf-8'><title>Taut Docs: {}</title><style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0}}h1{{color:#38bdf8}}.item{{background:#1e293b;border-radius:10px;padding:1rem 1.2rem;margin:1rem 0;border:1px solid #334155}}.badge{{display:inline-block;background:#0284c7;color:#fff;font-size:.75rem;padding:2px 8px;border-radius:999px;margin-bottom:.4rem}}code{{color:#f8fafc}}</style></head><body><h1>Taut API Reference: {}</h1>{}</body></html>",
            target, target, html_items
        );
        let _ = fs::write(out_dir.join("index.html"), html);
    }
    println!("Generated Taut API docs ({} public item(s)) -> `{}`", count, out_dir.display());
    ExitCode::SUCCESS
}


pub(crate) fn format_taut_source(src: &str) -> String {
    taut_syntax::format_taut_source(src)
}

fn collect_fmt_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)
            .map_err(|e| format!("error reading dir `{}`: {}", path.display(), e))?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(
                name,
                ".git" | "target" | ".taut-cache" | ".tenon-cache" | "node_modules" | ".venv"
            ) {
                continue;
            }
            if p.is_dir() {
                collect_fmt_files(&p, out)?;
            } else if p.extension().and_then(|e| e.to_str()) == Some("taut") {
                out.push(p);
            }
        }
        return Ok(());
    }
    Err(format!("path `{}` does not exist", path.display()))
}

pub(crate) fn cmd_fmt(args: &[String]) -> ExitCode {
    let check_only = args.iter().any(|a| a == "--check");
    let raw_paths: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if raw_paths.is_empty() {
        eprintln!("usage: taut fmt <file-or-dir>... [--check]");
        return ExitCode::from(2);
    }
    let mut files = Vec::new();
    for raw in raw_paths {
        if let Err(e) = collect_fmt_files(Path::new(raw), &mut files) {
            eprintln!("{}", e);
            return ExitCode::from(1);
        }
    }
    let mut dirty = false;
    for file in files {
        let src = match fs::read_to_string(&file) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error reading `{}`: {}", file.display(), e);
                return ExitCode::from(1);
            }
        };
        if let Err(e) = taut_syntax::parse(&src) {
            eprintln!("syntax error in `{}`: {}", file.display(), e);
            return ExitCode::from(1);
        }
        let formatted = format_taut_source(&src);
        if formatted != src {
            if check_only {
                eprintln!("would reformat `{}`", file.display());
                dirty = true;
            } else {
                if let Err(e) = fs::write(&file, &formatted) {
                    eprintln!("error writing `{}`: {}", file.display(), e);
                    return ExitCode::from(1);
                }
                println!("Formatted `{}`", file.display());
            }
        }
    }
    if dirty {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

