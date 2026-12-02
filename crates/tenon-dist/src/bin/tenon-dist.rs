use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use tenon_dist::agent::TenonAgentRuntime;
use tenon_dist::agent_tools::AgentToolkit;
use tenon_dist::authority::{AuthorityStore, ExecSlice};
use tenon_dist::openai_responses::OpenAIResponsesConfig;
use tenon_dist::run_distributed_qualification;
use tenon_dist::server::{serve_http, serve_http_with_options};
use tenon_dist::sync_kernel::UniversalSyncKernel;
use tenon_dist::worker::{http_rpc, run_external_worker};
use tenon_syntax::load_program_with_imports;
use tenon_verify::{check_program, verify_runtime_trace};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(2);
    }
    match args[1].as_str() {
        "serve" => cmd_serve(&args[2..]).await,
        "authority" => cmd_authority(&args[2..]).await,
        "worker" => cmd_worker(&args[2..]).await,
        "cluster-demo" => cmd_cluster_demo(&args[2..]).await,
        "agent" => cmd_agent(&args[2..]).await,
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown tenon-dist subcommand `{}`", other);
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    println!(
        r#"tenon-dist — Tenon Distributed Runtime, Fenced Authority/Worker & CLI Agent

USAGE:
  tenon-dist serve <app.tn> [--addr 127.0.0.1:8787] [--db :memory:] [--demo]
  tenon-dist authority <app.tn> [--addr 127.0.0.1:8787] [--db :memory:]
  tenon-dist worker --authority <url> [--id worker-1] [--session main] [--delay-ms 40] [--takeover] [--once]
  tenon-dist cluster-demo <app.tn>
  tenon-dist agent [--model <id>] [--spec <app.tn>] [--db <sqlite>] [-p <prompt>]"#
    );
}

fn load_and_parse(path: &str) -> Result<tenon_syntax::Program, String> {
    load_program_with_imports(Path::new(path))
}

async fn cmd_serve(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: tenon-dist serve <app.tn> [--addr 127.0.0.1:8787] [--db :memory:] [--demo]");
        return ExitCode::from(2);
    };
    let demo_mode = args.iter().any(|a| a == "--demo");
    let addr = args
        .windows(2)
        .find(|w| w[0] == "--addr")
        .map(|w| w[1].as_str())
        .unwrap_or("127.0.0.1:8787");
    let db_path = args
        .windows(2)
        .find(|w| w[0] == "--db")
        .map(|w| w[1].as_str())
        .unwrap_or(":memory:");

    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let report = check_program(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: cannot serve `{}` due to verification/protocol errors:", file);
        for d in &report.diagnostics {
            eprintln!("  error[{}] line {}: {}", d.code, d.span.line, d.message);
            for n in &d.notes {
                eprintln!("    note: {}", n);
            }
        }
        return ExitCode::from(1);
    }

    let Some(manifest) = report.manifest else {
        eprintln!("error: `{}` defines no distributed `@sync_view`/`@stream`/`@partition` items.", file);
        return ExitCode::from(1);
    };

    if demo_mode {
        println!("=== Tenon Distributed Prototype Demo ({}) ===", file);
        println!(
            "1) Protocol Constraint Solver compiled {} view(s), {} stream(s), {} subscriber(s) -> Universal SyncKernel",
            manifest.views.len(),
            manifest.streams.len(),
            manifest.subscribers.len()
        );
        match run_distributed_qualification(manifest.clone()).await {
            Ok(summary) => {
                println!("2) Live Multi-Worker Qualification (SQLite + Fencing + Turn DAG + Anti-Join + Channel Pacing):");
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            }
            Err(e) => {
                eprintln!("distributed qualification FAILED: {}", e);
                return ExitCode::from(1);
            }
        }

        let store = match AuthorityStore::open(Path::new(":memory:")) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("sqlite open failed: {}", e);
                return ExitCode::from(1);
            }
        };
        let kernel = Arc::new(UniversalSyncKernel::new(store, manifest));
        let bound = match serve_http(kernel, "127.0.0.1:0").await {
            Ok(b) => b,
            Err(e) => {
                eprintln!("failed to start HTTP/SSE server: {}", e);
                return ExitCode::from(1);
            }
        };
        match smoke_test_live_http_sse(&bound).await {
            Ok((ui_bytes, manifest_ok, sse_events)) => {
                println!(
                    "3) Live TCP HTTP/SSE Gateway smoke test on http://{}/ PASSED:",
                    bound
                );
                println!("   - GET / (Web UI with 33ms coalesce_window): {} bytes", ui_bytes);
                println!("   - GET /api/manifest: ok={}", manifest_ok);
                println!(
                    "   - POST /api/sessions/main/send + GET /api/client/stream received {} live SSE frames",
                    sse_events
                );
            }
            Err(e) => {
                eprintln!("live HTTP/SSE smoke test FAILED: {}", e);
                return ExitCode::from(1);
            }
        }
        return ExitCode::SUCCESS;
    }

    let store = match AuthorityStore::open(Path::new(db_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to open authority store `{}`: {}", db_path, e);
            return ExitCode::from(1);
        }
    };
    let kernel = Arc::new(UniversalSyncKernel::new(store, manifest));
    let bound = match serve_http(kernel, addr).await {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to bind `{}`: {}", addr, e);
            return ExitCode::from(1);
        }
    };
    println!("Tenon Distributed Runtime serving `{}`:", file);
    println!("  Web UI:      http://{}/", bound);
    println!("  SSE Stream:  http://{}/api/client/stream", bound);
    println!("  Manifest:    http://{}/api/manifest", bound);
    println!("  Channels:    http://{}/api/channels", bound);
    println!("Press Ctrl-C to stop.");
    let _ = tokio::signal::ctrl_c().await;
    ExitCode::SUCCESS
}

async fn smoke_test_live_http_sse(addr: &str) -> Result<(usize, bool, usize), String> {
    let ui_resp = http_request(addr, "GET", "/", None).await?;
    if !ui_resp.starts_with("HTTP/1.1 200") || !ui_resp.contains("tenon_client_store.wasm") {
        return Err("GET / did not serve expected WASM-backed 33ms Web UI".into());
    }
    let wasm_resp = http_request(addr, "GET", "/tenon_client_store.wasm", None).await?;
    if !wasm_resp.starts_with("HTTP/1.1 200") || !wasm_resp.contains("application/wasm") {
        return Err("GET /tenon_client_store.wasm did not return valid application/wasm".into());
    }

    let man_resp = http_request(addr, "GET", "/api/manifest", None).await?;
    let manifest_ok = man_resp.starts_with("HTTP/1.1 200") && man_resp.contains("FencedIncremental");
    if !manifest_ok {
        return Err("GET /api/manifest missing FencedIncremental archetype".into());
    }

    let mut sse_sock = TcpStream::connect(addr).await.map_err(|e| e.to_string())?;
    let sse_req = format!(
        "GET /api/client/stream HTTP/1.1\r\nHost: {}\r\nAccept: text/event-stream\r\n\r\n",
        addr
    );
    sse_sock
        .write_all(sse_req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut sse_reader = BufReader::new(sse_sock);

    loop {
        let mut line = String::new();
        sse_reader
            .read_line(&mut line)
            .await
            .map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            break;
        }
    }

    let mut saw_hello = false;
    let mut saw_delta = false;
    let mut saw_final_snapshot = false;
    let mut frames = 0usize;

    let addr_owned = addr.to_string();
    tokio::spawn(async move {
        let _ = http_request(
            &addr_owned,
            "POST",
            "/api/sessions/main/send",
            Some(r#"{"client_msg_id":"demo_1","text":"hello tenon live sse"}"#),
        )
        .await;
    });

    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(4);
    while tokio::time::Instant::now() < deadline {
        let mut line = String::new();
        let read_res = tokio::time::timeout(
            std::time::Duration::from_millis(800),
            sse_reader.read_line(&mut line),
        )
        .await;
        match read_res {
            Ok(Ok(0)) => break,
            Ok(Ok(_)) => {
                if let Some(payload) = line.strip_prefix("data: ") {
                    frames += 1;
                    if payload.contains(r#""event":"hello""#) {
                        saw_hello = true;
                    }
                    if payload.contains(r#""event":"session.delta""#) {
                        saw_delta = true;
                    }
                    if payload.contains(r#""event":"session.snapshot""#)
                        && payload.contains("verified and complete.")
                        && payload.contains(r#""live_bubble":null"#)
                    {
                        saw_final_snapshot = true;
                        break;
                    }
                }
            }
            _ => break,
        }
    }

    if !saw_hello || !saw_delta || !saw_final_snapshot {
        return Err(format!(
            "incomplete SSE flow (hello={}, delta={}, final_snapshot={}, frames={})",
            saw_hello, saw_delta, saw_final_snapshot, frames
        ));
    }

    Ok((ui_resp.len(), manifest_ok, frames))
}

async fn http_request(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<String, String> {
    let mut sock = TcpStream::connect(addr).await.map_err(|e| e.to_string())?;
    let payload = body.unwrap_or("");
    let req = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        method,
        path,
        addr,
        payload.len(),
        payload
    );
    sock.write_all(req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    sock.read_to_end(&mut buf)
        .await
        .map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

async fn cmd_authority(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: tenon-dist authority <app.tn> [--addr 127.0.0.1:8787] [--db :memory:]");
        return ExitCode::from(2);
    };
    let addr = args
        .windows(2)
        .find(|w| w[0] == "--addr")
        .map(|w| w[1].as_str())
        .unwrap_or("127.0.0.1:8787");
    let db_path = args
        .windows(2)
        .find(|w| w[0] == "--db")
        .map(|w| w[1].as_str())
        .unwrap_or(":memory:");

    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let report = check_program(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`.", file);
        return ExitCode::from(1);
    }
    let Some(manifest) = report.manifest else {
        eprintln!("error: `{}` defines no distributed manifest.", file);
        return ExitCode::from(1);
    };
    let store = match AuthorityStore::open(Path::new(db_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to open authority store `{}`: {}", db_path, e);
            return ExitCode::from(1);
        }
    };
    let kernel = Arc::new(UniversalSyncKernel::new(store, manifest));
    let bound = match serve_http_with_options(kernel, addr, false).await {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to bind `{}`: {}", addr, e);
            return ExitCode::from(1);
        }
    };
    println!(
        "[authority pid={}] listening on http://{} (external worker mode, db={})",
        std::process::id(),
        bound,
        db_path
    );
    let _ = tokio::signal::ctrl_c().await;
    ExitCode::SUCCESS
}

async fn cmd_worker(args: &[String]) -> ExitCode {
    let authority = args
        .windows(2)
        .find(|w| w[0] == "--authority")
        .map(|w| w[1].as_str())
        .unwrap_or("http://127.0.0.1:8787");
    let worker_id = args
        .windows(2)
        .find(|w| w[0] == "--id")
        .map(|w| w[1].as_str())
        .unwrap_or("worker-1");
    let session = args
        .windows(2)
        .find(|w| w[0] == "--session")
        .map(|w| w[1].as_str())
        .unwrap_or("main");
    let delay_ms: u64 = args
        .windows(2)
        .find(|w| w[0] == "--delay-ms")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(40);
    let takeover = args.iter().any(|a| a == "--takeover");
    let once = args.iter().any(|a| a == "--once");

    match run_external_worker(authority, worker_id, session, delay_ms, takeover, once).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[worker {}] error: {}", worker_id, e);
            ExitCode::from(1)
        }
    }
}

async fn cmd_cluster_demo(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: tenon-dist cluster-demo <app.tn>");
        return ExitCode::from(2);
    };
    let exe = match env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("failed to locate current exe: {}", e);
            return ExitCode::from(1);
        }
    };

    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        l.local_addr().unwrap().port()
    };
    let addr = format!("127.0.0.1:{}", port);
    let db_file = format!("/tmp/tenon_cluster_demo_{}.db", std::process::id());
    let _ = fs::remove_file(&db_file);

    println!("=== Tenon Multi-Process Distributed Chaos Demo ({}) ===", file);
    let mut auth_proc = match std::process::Command::new(&exe)
        .args(["authority", file, "--addr", &addr, "--db", &db_file])
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("failed to spawn authority process: {}", e);
            return ExitCode::from(1);
        }
    };
    let auth_pid = auth_proc.id();

    let mut ready = false;
    for _ in 0..40 {
        if let Ok((200, _)) = http_rpc(&addr, "GET", "/api/state", "").await {
            ready = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    if !ready {
        let _ = auth_proc.kill();
        eprintln!("authority process did not become ready");
        return ExitCode::from(1);
    }

    let mut w1_proc = std::process::Command::new(&exe)
        .args([
            "worker",
            "--authority",
            &format!("http://{}", addr),
            "--id",
            "worker-1",
            "--delay-ms",
            "250",
        ])
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .expect("spawn worker-1");
    let w1_pid = w1_proc.id();

    let (sc, _) = http_rpc(
        &addr,
        "POST",
        "/api/sessions/main/send",
        r#"{"client_msg_id":"cluster_m1","text":"survive sigkill failover"}"#,
    )
    .await
    .unwrap();
    assert_eq!(sc, 200);

    let mut w1_claimed = false;
    for _ in 0..50 {
        if let Ok((200, body)) = http_rpc(&addr, "GET", "/api/state", "").await {
            if body.contains(r#""phase": "executing""#) && body.contains(r#""exec_epoch": 1"#) {
                w1_claimed = true;
                break;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    }
    if !w1_claimed {
        let _ = w1_proc.kill();
        let _ = auth_proc.kill();
        eprintln!("worker-1 did not claim epoch 1");
        return ExitCode::from(1);
    }

    println!(
        ">>> Injecting REAL SIGKILL (kill -9) on Worker-1 (pid={}) mid-execution on epoch=1!",
        w1_pid
    );
    let _ = w1_proc.kill();
    let _ = w1_proc.wait();

    let mut w2_proc = std::process::Command::new(&exe)
        .args([
            "worker",
            "--authority",
            &format!("http://{}", addr),
            "--id",
            "worker-2",
            "--takeover",
            "--once",
            "--delay-ms",
            "10",
        ])
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .expect("spawn worker-2");
    let w2_pid = w2_proc.id();
    let w2_status = w2_proc.wait().expect("wait worker-2");
    assert!(w2_status.success(), "worker-2 failed");

    let stale_slice = ExecSlice {
        session_id: "main".into(),
        worker_id: "zombie-worker-1".into(),
        conv_gen: 1,
        branch_id: 1,
        run_id: "run_cluster_m1".into(),
        stream_id: "stream_stale".into(),
        exec_epoch: 1,
        prompt: "stale".into(),
    };
    let (proxy_409, proxy_body) = http_rpc(
        &addr,
        "POST",
        "/rpc/proxy/token",
        &serde_json::json!({"slice": stale_slice, "seq": 99, "delta": "zombie"}).to_string(),
    )
    .await
    .unwrap();
    let (commit_409, commit_body) = http_rpc(
        &addr,
        "POST",
        "/rpc/commit",
        &serde_json::json!({"slice": stale_slice, "assistant_text": "zombie commit"}).to_string(),
    )
    .await
    .unwrap();

    let (_, gc_body) = http_rpc(&addr, "POST", "/api/admin/gc_floor", r#"{"retain_last":0}"#)
        .await
        .unwrap();
    let (sync_410, sync_body) = http_rpc(&addr, "GET", "/api/sessions/main/sync?since_seq=0", "")
        .await
        .unwrap();

    let (_, state_body) = http_rpc(&addr, "GET", "/api/state", "").await.unwrap();
    let (_, trace_body) = http_rpc(&addr, "GET", "/api/trace", "").await.unwrap();

    let _ = auth_proc.kill();
    let _ = auth_proc.wait();
    let _ = fs::remove_file(&db_file);
    let _ = fs::remove_file(format!("{}-wal", db_file));
    let _ = fs::remove_file(format!("{}-shm", db_file));

    println!("=== Multi-Process Cluster Qualification Summary ===");
    println!("  OS Processes: authority pid={}, killed worker-1 pid={}, takeover worker-2 pid={}", auth_pid, w1_pid, w2_pid);
    println!("  Stale Proxy RPC (epoch=1 vs 2):   HTTP {} -> {}", proxy_409, proxy_body.trim());
    println!("  Stale Storage RPC (epoch=1 vs 2): HTTP {} -> {}", commit_409, commit_body.trim());
    println!("  Journal GC floor advance:         {}", gc_body.trim());
    println!("  Offline Sync (since_seq=0):       HTTP {} -> {}", sync_410, sync_body.trim());
    println!("  Trace Refinement Verification:    {}", trace_body.trim());

    let ok = proxy_409 == 409
        && commit_409 == 409
        && sync_410 == 410
        && state_body.contains("worker-2")
        && state_body.contains("sandbox_pid=")
        && trace_body.contains(r#""ok": true"#);

    if ok {
        println!("MULTI-PROCESS CLUSTER DEMO PASSED 100%");
        ExitCode::SUCCESS
    } else {
        eprintln!("MULTI-PROCESS CLUSTER DEMO FAILED; state={}", state_body);
        ExitCode::from(1)
    }
}

async fn cmd_agent(args: &[String]) -> ExitCode {
    let model_arg = args
        .windows(2)
        .find(|w| w[0] == "--model" || w[0] == "-m")
        .map(|w| w[1].as_str())
        .unwrap_or("gpt-6-luna");
    let effort_arg = args
        .windows(2)
        .find(|w| w[0] == "--effort")
        .map(|w| w[1].as_str());
    let spec_file = args
        .windows(2)
        .find(|w| w[0] == "--spec")
        .map(|w| w[1].as_str())
        .unwrap_or("examples/dast_os_kernel/kernel_v2.tn");
    let db_path = args
        .windows(2)
        .find(|w| w[0] == "--db")
        .map(|w| w[1].as_str())
        .unwrap_or(":memory:");
    let session_id = args
        .windows(2)
        .find(|w| w[0] == "--session")
        .map(|w| w[1].as_str())
        .unwrap_or("main");
    let env_file = args
        .windows(2)
        .find(|w| w[0] == "--env-file")
        .map(|w| Path::new(w[1].as_str()));
    let workspace = args
        .windows(2)
        .find(|w| w[0] == "--workspace" || w[0] == "-C")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let allow_outside = args.iter().any(|a| a == "--allow-outside-workspace");
    let single_prompt = args
        .windows(2)
        .find(|w| w[0] == "--prompt" || w[0] == "-p")
        .map(|w| w[1].clone());

    let manifest = if Path::new(spec_file).exists() {
        let prog = match load_and_parse(spec_file) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error loading spec `{}`: {}", spec_file, e);
                return ExitCode::from(1);
            }
        };
        let rep = check_program(&prog);
        if !rep.ok {
            eprintln!("FAIL-CLOSED: spec `{}` failed verification.", spec_file);
            return ExitCode::from(1);
        }
        rep.manifest.unwrap_or_else(default_agent_manifest)
    } else {
        default_agent_manifest()
    };

    let llm_cfg = match OpenAIResponsesConfig::load(model_arg, env_file, effort_arg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("OpenAI configuration error: {}", e);
            eprintln!("Hint: export OPENAI_API_KEY=... or pass --env-file /path/to/.env");
            return ExitCode::from(1);
        }
    };

    let store = match AuthorityStore::open(Path::new(db_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to open SQLite authority `{}`: {}", db_path, e);
            return ExitCode::from(1);
        }
    };
    let kernel = Arc::new(UniversalSyncKernel::new(store, manifest));
    let toolkit = AgentToolkit::new(workspace, allow_outside);
    let mut agent = TenonAgentRuntime::new(kernel, llm_cfg, toolkit, session_id);

    if let Some(prompt) = single_prompt {
        println!(
            "Tenon Agent [model={} effort={} workspace={}]",
            agent.llm_cfg.model,
            agent.llm_cfg.reasoning_effort,
            agent.toolkit.workspace_root.display()
        );
        match agent.run_turn(&prompt, true).await {
            Ok(rep) => {
                let trace_ok = verify_runtime_trace(&agent.kernel.snapshot_trace()).ok;
                println!(
                    "[done] branch=#{} epoch={} rounds={} tools={} tokens(in={} cached={} out={}) cost=${:.6} trace_refinement={}",
                    rep.branch_id,
                    rep.exec_epoch,
                    rep.rounds,
                    rep.tool_calls_executed.len(),
                    rep.usage.input_tokens,
                    rep.usage.cached_tokens,
                    rep.usage.output_tokens,
                    rep.usage.estimated_cost_usd,
                    trace_ok
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("agent error: {}", e);
                return ExitCode::from(1);
            }
        }
    }

    println!("==================================================================");
    println!("  Tenon Interactive CLI Agent (dast-os OpenAI Responses API)");
    println!("  Model:     {} (reasoning={})", agent.llm_cfg.model, agent.llm_cfg.reasoning_effort);
    println!("  Workspace: {}", agent.toolkit.workspace_root.display());
    println!("  Tools:     shell, read_file, write_file, edit_file, list_dir, grep_search");
    println!("  Authority: SQLite WAL ({}) | Hard exec_epoch Fencing | Turn DAG", db_path);
    println!("  Commands:  /model <luna|sol|terra|astra>  /state  /trace  /clear  /help  /exit");
    println!("==================================================================");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    loop {
        print!("\ntenon[{}]> ", agent.llm_cfg.model);
        let _ = io::stdout().flush();

        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => {
                println!("\nBye.");
                break;
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("stdin error: {}", e);
                break;
            }
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit" | "exit" | "quit") {
            println!("Bye.");
            break;
        }
        if trimmed == "/help" {
            println!("Commands: /model <id> | /state | /trace | /steer <msg> | /clear | /exit");
            continue;
        }
        if let Some(m) = trimmed.strip_prefix("/model ") {
            agent.switch_model(m.trim());
            println!("Switched model -> {} (reasoning={})", agent.llm_cfg.model, agent.llm_cfg.reasoning_effort);
            continue;
        }
        if trimmed == "/state" || trimmed == "/branch" {
            match agent.kernel.authority.read_session_view(&agent.session_id) {
                Ok(v) => println!(
                    "session={} branch=#{} epoch={} phase={} history_turns={} audit_receipts={} journal_head={}",
                    v.session_id, v.active_branch, v.exec_epoch, v.phase,
                    v.history.len(), v.late_audit_receipts, v.journal_head_seq
                ),
                Err(e) => eprintln!("state error: {}", e),
            }
            continue;
        }
        if trimmed == "/trace" {
            let tr = verify_runtime_trace(&agent.kernel.snapshot_trace());
            println!("{}", serde_json::to_string_pretty(&tr).unwrap());
            continue;
        }
        if let Some(st) = trimmed.strip_prefix("/steer ") {
            let cid = format!("steer_{}", agent.conversation_items.len());
            match agent.kernel.authority.enqueue_steer(&agent.session_id, &cid, st.trim()) {
                Ok(()) => println!("Enqueued P0 steering instruction."),
                Err(e) => eprintln!("steer error: {}", e),
            }
            continue;
        }
        if trimmed == "/clear" {
            agent.reset_conversation();
            println!("Cleared conversation context.");
            continue;
        }

        let run_fut = agent.run_turn(trimmed, true);
        tokio::select! {
            res = run_fut => {
                match res {
                    Ok(rep) => {
                        println!(
                            "\n[branch=#{} epoch={} rounds={} tools={} in={} cached={} out={} cost=${:.6}]",
                            rep.branch_id, rep.exec_epoch, rep.rounds, rep.tool_calls_executed.len(),
                            rep.usage.input_tokens, rep.usage.cached_tokens, rep.usage.output_tokens,
                            rep.usage.estimated_cost_usd
                        );
                    }
                    Err(e) => eprintln!("\n[agent error] {}", e),
                }
            }
            _ = tokio::signal::ctrl_c() => {
                println!("\n[interrupted] Ctrl-C received; fencing active epoch and opening clean branch...");
                let cid = format!("ctrlc_{}", std::process::id());
                let _ = agent.kernel.authority.interrupt(&agent.session_id, &cid, "(interrupted by Ctrl-C)");
            }
        }
    }
    ExitCode::SUCCESS
}

fn default_agent_manifest() -> tenon_verify::DistributedAppManifest {
    tenon_verify::DistributedAppManifest {
        partitioned_entities: vec!["AgentSession".into()],
        streams: vec![tenon_verify::ResolvedStreamSpec {
            name: "ActiveTurnStream".into(),
            durability: "Volatile".into(),
            db_writes_per_delta: 0,
            slow_consumer_policy: "DropAndResync".into(),
        }],
        views: vec![tenon_verify::ResolvedViewSpec {
            name: "SessionMsgList".into(),
            sync_id: "session.msg_list".into(),
            archetype: tenon_verify::SyncArchetypeKind::FencedIncremental,
            max_items: 50,
            max_payload_bytes: 16 * 1024 * 1024,
            max_frame_bytes: 4 * 1024 * 1024,
            journal_budget_bytes: Some(16 * 1024 * 1024),
            bounded_reset: true,
            uses_anti_join_overlay: true,
        }],
        subscribers: vec![],
    }
}
