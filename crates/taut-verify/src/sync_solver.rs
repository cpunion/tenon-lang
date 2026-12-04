//! Distributed SyncKernel Manifest Data Contract.
//!
//! All `@sync.*` topology constraint solving (`P2010`, `P2014`, archetype derivation,
//! dead-stream elimination) is implemented in **pure Taut metaprogramming** inside
//! `std/sync/topology.taut` via `@comptime.check` + `comptime_emit_artifact("sync.manifest", ...)`.
//! The compiler contains ZERO hardcoded sync constraint logic; this module merely
//! deserializes the emitted JSON artifact for `taut-dist` and `taut check`.

use crate::checker::Diagnostic;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use taut_syntax::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SyncArchetypeKind {
    SnapshotReplace,
    FencedIncremental,
    VolatilePrefixDelta,
    DigestRefBlob,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedViewSpec {
    pub name: String,
    pub sync_id: String,
    pub archetype: SyncArchetypeKind,
    pub max_items: u64,
    pub max_payload_bytes: u64,
    pub max_frame_bytes: u64,
    pub journal_budget_bytes: Option<u64>,
    pub bounded_reset: bool,
    pub uses_anti_join_overlay: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedStreamSpec {
    pub name: String,
    pub durability: String,
    pub db_writes_per_delta: u64,
    pub slow_consumer_policy: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedSubscriberSpec {
    pub name: String,
    pub kind: String, // "client" | "channel"
    pub channel_id: Option<String>,
    pub bound_view: String,
    pub coalesce_ms: Option<u64>,
    pub throttle_ms: Option<u64>,
    pub split_bytes: Option<u64>,
    pub debounce_cards_ms: Option<u64>,
    pub dead_stream_eliminated: bool,
    pub persist_overlay_forbidden: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedAppManifest {
    pub partitioned_entities: Vec<String>,
    pub streams: Vec<ResolvedStreamSpec>,
    pub views: Vec<ResolvedViewSpec>,
    pub subscribers: Vec<ResolvedSubscriberSpec>,
}

/// Reads the `DistributedAppManifest` JSON artifact emitted by pure-Taut `std/sync/topology.taut`
/// (`@comptime.check`) from `program.comptime_artifacts`.
pub fn solve_distributed_manifest(
    program: &Program,
) -> Result<Option<DistributedAppManifest>, Vec<Diagnostic>> {
    let Some(raw_json) = program.comptime_artifacts.get("sync.manifest") else {
        return Ok(None);
    };
    match serde_json::from_str::<DistributedAppManifest>(raw_json) {
        Ok(m) => Ok(Some(m)),
        Err(e) => Err(vec![Diagnostic {
            code: "P2019".into(),
            message: format!("invalid `sync.manifest` comptime artifact JSON: {}", e),
            span: Span::default(),
            notes: vec![],
            counterexample: BTreeMap::new(),
        }]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_inline_with_std(src: &str) -> Program {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let fake_path = repo_root.join("examples/dast_mini/__sync_solver_test_inline.taut");
        let mut overlays = BTreeMap::new();
        overlays.insert(fake_path.clone(), src.to_string());
        taut_syntax::load_package_with_overlays(
            &fake_path,
            taut_syntax::LoadMode::Production,
            &BTreeMap::new(),
            &overlays,
        )
        .expect("load inline sync test with std/sync/topology.taut")
    }

    #[test]
    fn derives_universal_manifest_and_dead_stream_elimination() {
        let prog = load_inline_with_std(
            r#"
import std.sync.topology as sync

@sync.stream(durability = "Volatile", db_writes = 0, slow_consumer = "DropAndResync")
pub record TokenStream { session_id Text }

@sync.view("session.msg_list", max_items = 50, max_payload = 16 MiB, max_frame = 4 MiB, journal_budget = 16 MiB, offline_recovery = "BoundedReset", anti_join = true)
pub record MsgView { session_id Text }

@sync.subscriber(bind = "MsgView", coalesce_ms = 33, debounce_cards_ms = 100)
pub record WebSub { session_id Text }

@sync.channel("telegram", bind = "MsgView", supports_edit = true, max_bytes = 4096, rate_limit_ms = 1200)
@sync.channel("email", bind = "MsgView", supports_edit = false)
pub record OutboundSink { session_id Text }
"#,
        );
        assert!(
            prog.comptime_diagnostics.is_empty(),
            "unexpected comptime diagnostics: {:?}",
            prog.comptime_diagnostics
        );
        let manifest = solve_distributed_manifest(&prog)
            .expect("should solve via pure-Taut std/sync/topology.taut")
            .expect("manifest");
        assert_eq!(manifest.views.len(), 1);
        assert_eq!(manifest.views[0].archetype, SyncArchetypeKind::FencedIncremental);
        assert!(manifest.views[0].uses_anti_join_overlay);
        assert_eq!(manifest.subscribers.len(), 3);
        let tg = manifest
            .subscribers
            .iter()
            .find(|s| s.channel_id.as_deref() == Some("telegram"))
            .unwrap();
        assert!(!tg.dead_stream_eliminated);
        assert_eq!(tg.throttle_ms, Some(1200));
        assert_eq!(tg.split_bytes, Some(4096));
        let email = manifest
            .subscribers
            .iter()
            .find(|s| s.channel_id.as_deref() == Some("email"))
            .unwrap();
        assert!(email.dead_stream_eliminated);
    }

    #[test]
    fn rejects_never_reset_with_bounded_journal() {
        let prog = load_inline_with_std(
            r#"
import std.sync.topology as sync

@sync.view("bad.view", journal_budget = 4 MiB, offline_recovery = "NeverReset")
pub record BadView { id Text }
"#,
        );
        assert!(
            prog.comptime_diagnostics.iter().any(|d| d.code == "P2014"),
            "expected P2014 from pure-Taut std/sync/topology.taut, got {:?}",
            prog.comptime_diagnostics
        );
    }
}
