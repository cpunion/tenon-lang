use std::{fs, path::Path, process::Command};

use taut_syntax::{Item, parse};
use taut_verify::{check_evolution, emit_expand_contract_sql, verify_pure_migration_fns};

#[test]
fn sqlite_retains_note_and_v1_edit_through_online_rollback() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = include_str!("../../../examples/evolution/order_v2.taut");
    let v1 = parse(include_str!("../../../examples/evolution/order_v1.taut")).unwrap();
    let v2 = parse(source).unwrap();
    let report = check_evolution(&v1, &v2);
    assert!(report.safe_to_release, "{report:?}");
    let ddl = emit_expand_contract_sql(&v1, &v2, &report);
    let lens = v2
        .items
        .iter()
        .find_map(|item| match item {
            Item::Evolution(lens) => Some(lens),
            _ => None,
        })
        .unwrap();

    // Compile the very same bodies the evolution verifier saw, using ordinary
    // record names so the JIT can call them. The archive travels through SQLite.
    let body = |f: &taut_syntax::FnDecl| {
        let span = f.body.span;
        source[span.start..span.end]
            .replace("Order@v1", "OldOrder")
            .replace("Order@v2", "NewOrder")
    };
    let functions = format!(
        r#"
record OldOrder {{ amount Int64 where self >= 0 }}
record NewOrder {{ amount Int64 where self > 0
    note Option[Text] = None }}
record LegacyZero {{ original_amount Int64 where self == 0 }}
pure fn up(old OldOrder) (NewOrder, Option[LegacyZero]) {}
pure fn down(new NewOrder, arch Option[LegacyZero]) OldOrder {}
pure fn reup(current OldOrder, retained_note Option[Text], prev_arch Option[LegacyZero]) (NewOrder, Option[LegacyZero]) {}
"#,
        body(lens.up.as_ref().unwrap()),
        body(lens.down.as_ref().unwrap()),
        body(lens.reup.as_ref().unwrap())
    );
    let plain = verify_pure_migration_fns(
        &parse(&functions).unwrap(),
        "OldOrder",
        "NewOrder",
        "up",
        "down",
        Some("reup"),
        &lens.retain_fields,
        &lens.allow_loss_fields,
    )
    .unwrap();
    assert!(
        plain.totality_proved && plain.roundtrip_proved && plain.reup_proved == Some(true),
        "{plain:?}"
    );

    let dir = std::env::temp_dir().join(format!(
        "taut-order-storage-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let path = serde_json::to_string(&dir.join("orders.sqlite")).unwrap();
    let program = format!(
        "import \"std/db/sqlite.taut\"\nimport \"std/text/text.taut\"\nimport \"std/os/io.taut\"\n{functions}\n{}\npub fn main() Int {{ match exercise({path}, {}) {{ Ok(n) => n Err(e) => {{ println(e); -1 }} }} }}",
        include_str!("fixtures/order_storage.taut"),
        serde_json::to_string(&ddl).unwrap()
    );
    let file = dir.join("storage.taut");
    fs::write(&file, program).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_taut"))
        .current_dir(&root)
        .arg("run")
        .arg(&file)
        .output()
        .unwrap();
    fs::remove_dir_all(&dir).unwrap();
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        result.status.success() && log.contains("main() => 1\n") && log.contains("live_objects=0"),
        "{log}"
    );
}
