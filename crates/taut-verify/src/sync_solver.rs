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

/// Protocol Constraint Solver:
/// Compiles declarative `@sync.view`, `@sync.stream`, `@sync.subscriber`, `@sync.client`,
/// `@sync.channel`, and `@sync.partition` attributes on ordinary `record` declarations
/// into ONE minimal Universal SyncKernel manifest — rejecting contradictory bounds at compile time!
pub fn solve_distributed_manifest(
    program: &Program,
) -> Result<Option<DistributedAppManifest>, Vec<Diagnostic>> {
    let mut errors = Vec::new();
    let mut partitioned_entities = Vec::new();
    let mut streams = Vec::new();
    let mut views = Vec::new();
    let mut subscribers = Vec::new();

    for item in &program.items {
        if let Item::Record(r) = item {
            if r.attrs.iter().any(|a| a.name == "sync.partition") {
                partitioned_entities.push(r.name.clone());
            }
            if r.attrs.iter().any(|a| a.name == "sync.stream") {
                let durability = attr_ident_or_str(&r.attrs, "sync.stream", "durability")
                    .unwrap_or_else(|| "Volatile".into());
                let db_writes = attr_int(&r.attrs, "sync.stream", "db_writes").unwrap_or(0);
                let slow_consumer = attr_ident_or_str(&r.attrs, "sync.stream", "slow_consumer")
                    .unwrap_or_else(|| "DropAndResync".into());
                if durability == "Volatile" && db_writes > 0 {
                    errors.push(Diagnostic {
                        code: "P2010".into(),
                        message: format!(
                            "volatile stream `{}` forbids per-delta DB writes (found db_writes = {})",
                            r.name, db_writes
                        ),
                        span: r.span,
                        notes: vec!["set `db_writes = 0` to keep hot token streams off AuthorityTxn".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                streams.push(ResolvedStreamSpec {
                    name: r.name.clone(),
                    durability,
                    db_writes_per_delta: db_writes as u64,
                    slow_consumer_policy: slow_consumer,
                });
            }
            if let Some(sv) = r.attrs.iter().find(|a| a.name == "sync.view") {
                let sync_id = sv
                    .args
                    .first()
                    .and_then(|arg| match &arg.value.kind {
                        ExprKind::Str(s) if arg.key.is_none() => Some(s.clone()),
                        _ => None,
                    })
                    .or_else(|| attr_ident_or_str(&r.attrs, "sync.view", "sync_id"))
                    .unwrap_or_else(|| r.name.clone());
                let durability = attr_ident_or_str(&r.attrs, "sync.view", "durability")
                    .unwrap_or_else(|| "Reconstructible".into());
                let max_items = attr_int(&r.attrs, "sync.view", "max_items")
                    .or_else(|| attr_int(&r.attrs, "sync.view", "window"))
                    .unwrap_or(64) as u64;
                let max_frame = attr_bytes(&r.attrs, "sync.view", "max_frame").unwrap_or(4 * 1024 * 1024);
                let max_payload = attr_bytes(&r.attrs, "sync.view", "max_payload").unwrap_or(max_frame);
                let journal_budget = attr_bytes(&r.attrs, "sync.view", "journal_budget");
                let offline_recovery = attr_ident_or_str(&r.attrs, "sync.view", "offline_recovery")
                    .unwrap_or_else(|| "BoundedReset".into());
                if journal_budget.is_some() && offline_recovery == "NeverReset" {
                    errors.push(Diagnostic {
                        code: "P2014".into(),
                        message: format!(
                            "unsatisfiable sync protocol constraints on `{}`: `offline_recovery = NeverReset` contradicts bounded `journal_budget`",
                            r.name
                        ),
                        span: r.span,
                        notes: vec![
                            "under arbitrary offline duration, a bounded journal will advance `floor` past stale checkpoints".into(),
                            "change `offline_recovery` to `BoundedReset` (enables 410 reset_required + staging rebuild)".into(),
                        ],
                        counterexample: BTreeMap::new(),
                    });
                }
                let archetype = if durability == "Volatile" {
                    SyncArchetypeKind::VolatilePrefixDelta
                } else if durability == "ImmutableByDigest" {
                    SyncArchetypeKind::DigestRefBlob
                } else if max_payload > max_frame || journal_budget.is_some() {
                    SyncArchetypeKind::FencedIncremental
                } else {
                    SyncArchetypeKind::SnapshotReplace
                };
                let uses_anti_join = sv.args.iter().any(|a| {
                    a.key.as_deref() == Some("anti_join")
                        && matches!(a.value.kind, ExprKind::Bool(true) | ExprKind::Str(_) | ExprKind::Ident(_))
                });
                views.push(ResolvedViewSpec {
                    name: r.name.clone(),
                    sync_id,
                    archetype,
                    max_items,
                    max_payload_bytes: max_payload,
                    max_frame_bytes: max_frame,
                    journal_budget_bytes: journal_budget,
                    bounded_reset: offline_recovery == "BoundedReset",
                    uses_anti_join_overlay: uses_anti_join,
                });
            }
            let has_sub = r.attrs.iter().any(|a| a.name == "sync.subscriber");
            let has_client = r.attrs.iter().any(|a| a.name == "sync.client");
            let channel_attrs: Vec<&Attr> = r
                .attrs
                .iter()
                .filter(|a| a.name == "sync.channel")
                .collect();
            if has_sub || has_client || !channel_attrs.is_empty() {
                let bound_view = attr_ident_or_str(&r.attrs, "sync.subscriber", "bind")
                    .or_else(|| attr_ident_or_str(&r.attrs, "sync.client", "bind"))
                    .or_else(|| attr_ident_or_str(&r.attrs, "sync.channel", "bind"))
                    .unwrap_or_default();
                if has_client || (has_sub && channel_attrs.is_empty()) {
                    let coalesce_ms = attr_int(&r.attrs, "sync.subscriber", "coalesce_ms")
                        .or_else(|| attr_int(&r.attrs, "sync.client", "coalesce_ms"))
                        .map(|v| v as u64);
                    let debounce_cards_ms = attr_int(&r.attrs, "sync.subscriber", "debounce_cards_ms")
                        .or_else(|| attr_int(&r.attrs, "sync.client", "debounce_cards_ms"))
                        .map(|v| v as u64);
                    subscribers.push(ResolvedSubscriberSpec {
                        name: r.name.clone(),
                        kind: "client".into(),
                        channel_id: None,
                        bound_view: bound_view.clone(),
                        coalesce_ms,
                        throttle_ms: None,
                        split_bytes: None,
                        debounce_cards_ms,
                        dead_stream_eliminated: false,
                        persist_overlay_forbidden: true,
                    });
                }
                for ch_attr in channel_attrs {
                    let ch_id = ch_attr.args.first().and_then(|a| match &a.value.kind {
                        ExprKind::Str(s) if a.key.is_none() => Some(s.clone()),
                        _ => None,
                    });
                    let ch_bound = ch_attr
                        .args
                        .iter()
                        .find(|a| a.key.as_deref() == Some("bind"))
                        .and_then(|a| match &a.value.kind {
                            ExprKind::Ident(s) | ExprKind::Str(s) => Some(s.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| bound_view.clone());
                    let supports_edit = ch_attr
                        .args
                        .iter()
                        .find(|a| a.key.as_deref() == Some("supports_edit"))
                        .and_then(|a| match &a.value.kind {
                            ExprKind::Bool(b) => Some(*b),
                            _ => None,
                        })
                        .unwrap_or(true);
                    let max_bytes = ch_attr
                        .args
                        .iter()
                        .find(|a| a.key.as_deref() == Some("max_bytes"))
                        .and_then(|a| expr_bytes(&a.value));
                    let rate_ms = ch_attr
                        .args
                        .iter()
                        .find(|a| a.key.as_deref() == Some("rate_limit_ms"))
                        .and_then(|a| match &a.value.kind {
                            ExprKind::Int(n) => Some(*n as u64),
                            ExprKind::UnitValue { value, unit } if unit == "ms" => {
                                Some(*value as u64)
                            }
                            _ => None,
                        });
                    subscribers.push(ResolvedSubscriberSpec {
                        name: format!("{}_{}", r.name, ch_id.as_deref().unwrap_or("ch")),
                        kind: "channel".into(),
                        channel_id: ch_id,
                        bound_view: ch_bound,
                        coalesce_ms: None,
                        throttle_ms: if supports_edit { rate_ms } else { None },
                        split_bytes: max_bytes,
                        debounce_cards_ms: None,
                        dead_stream_eliminated: !supports_edit,
                        persist_overlay_forbidden: true,
                    });
                }
            }
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    if partitioned_entities.is_empty()
        && streams.is_empty()
        && views.is_empty()
        && subscribers.is_empty()
    {
        return Ok(None);
    }

    Ok(Some(DistributedAppManifest {
        partitioned_entities,
        streams,
        views,
        subscribers,
    }))
}

fn attr_ident_or_str(attrs: &[Attr], attr_name: &str, key: &str) -> Option<String> {
    let a = attrs.iter().find(|x| x.name == attr_name)?;
    let arg = a.args.iter().find(|x| x.key.as_deref() == Some(key))?;
    match &arg.value.kind {
        ExprKind::Ident(s) | ExprKind::Str(s) => Some(s.clone()),
        _ => None,
    }
}

fn attr_int(attrs: &[Attr], attr_name: &str, key: &str) -> Option<i64> {
    let a = attrs.iter().find(|x| x.name == attr_name)?;
    let arg = a.args.iter().find(|x| x.key.as_deref() == Some(key))?;
    match &arg.value.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::UnitValue { value, .. } => Some(*value),
        _ => None,
    }
}

fn attr_bytes(attrs: &[Attr], attr_name: &str, key: &str) -> Option<u64> {
    let a = attrs.iter().find(|x| x.name == attr_name)?;
    let arg = a.args.iter().find(|x| x.key.as_deref() == Some(key))?;
    expr_bytes(&arg.value)
}

fn expr_bytes(expr: &Expr) -> Option<u64> {
    match &expr.kind {
        ExprKind::Int(n) => Some(*n as u64),
        ExprKind::UnitValue { value, unit } => {
            let v = *value as u64;
            match unit.as_str() {
                "B" => Some(v),
                "KiB" => Some(v * 1024),
                "MiB" => Some(v * 1024 * 1024),
                "GiB" => Some(v * 1024 * 1024 * 1024),
                _ => Some(v),
            }
        }
        ExprKind::Tuple(elems) => elems.iter().find_map(expr_bytes),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attribute_converged_stream_view_subscriber_records_pass_and_catch_contradictions() {
        let good = parse(
            r#"
@sync.stream(durability = "Volatile", db_writes = 0, slow_consumer = "DropAndResync")
pub record TokenStream { seq Int }

@sync.view("session.msg_list", max_items = 50, max_payload = 16 MiB, max_frame = 4 MiB, journal_budget = 16 MiB, offline_recovery = "BoundedReset", anti_join = true)
pub record MsgView { count Int }

@sync.subscriber(bind = "MsgView", coalesce_ms = 33, debounce_cards_ms = 100)
pub record WebClient { id Int }

@sync.channel("telegram", bind = "MsgView", supports_edit = true, max_bytes = 4096, rate_limit_ms = 1200)
@sync.channel("email", bind = "MsgView", supports_edit = false)
pub record OutboundSink { id Int }
"#,
        )
        .unwrap();
        let manifest = solve_distributed_manifest(&good)
            .expect("valid attribute-based sync manifest must solve")
            .expect("must produce manifest");
        assert_eq!(manifest.streams.len(), 1);
        assert_eq!(manifest.views.len(), 1);
        assert_eq!(manifest.views[0].archetype, SyncArchetypeKind::FencedIncremental);
        assert!(manifest.views[0].uses_anti_join_overlay);
        assert_eq!(manifest.subscribers.len(), 3);
        assert_eq!(manifest.subscribers[0].coalesce_ms, Some(33));
        assert_eq!(manifest.subscribers[0].debounce_cards_ms, Some(100));
        assert_eq!(manifest.subscribers[1].throttle_ms, Some(1200));
        assert!(manifest.subscribers[2].dead_stream_eliminated);

        let bad = parse(
            r#"
@sync.view("bad.view", journal_budget = 4 MiB, offline_recovery = "NeverReset")
pub record BadView { x Int }
"#,
        )
        .unwrap();
        let errs = solve_distributed_manifest(&bad).unwrap_err();
        assert!(errs.iter().any(|d| d.code == "P2014"), "expected P2014, got {:?}", errs);
    }
}
