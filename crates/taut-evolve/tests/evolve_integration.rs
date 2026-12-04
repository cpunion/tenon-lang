use taut_evolve::{
    CompatVerdict, append_evolution_lock, check_evolution, emit_expand_contract_sql,
};
use taut_syntax::parse;

#[test]
fn evolution_discovers_century_leap_year_counterexample_1900() {
    let v1 = parse(r#"
import std.evolve
pub pure fn is_leap_year(y Int) Bool { y % 4 == 0 }
pub pure fn days_in_month(y Int, m Int) Int {
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}
@evolve.schema("calendar.Date")
pub record Date {
    @evolve.field(1) year  Int where 1 <= self && self <= 9999
    @evolve.field(2) month Int where 1 <= self && self <= 12
    @evolve.field(3) day   Int where 1 <= self && self <= days_in_month(year, month)
}
"#).unwrap();
    let v2 = parse(r#"
import std.evolve
pub pure fn is_leap_year(y Int) Bool { (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0) }
pub pure fn days_in_month(y Int, m Int) Int {
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}
@evolve.schema("calendar.Date")
pub record Date {
    @evolve.field(1) year  Int where 1 <= self && self <= 9999
    @evolve.field(2) month Int where 1 <= self && self <= 12
    @evolve.field(3) day   Int where 1 <= self && self <= days_in_month(year, month)
}
"#).unwrap();
    let rep = check_evolution(&v1, &v2);
    assert!(!rep.safe_to_release);
    assert_eq!(rep.entities[0].verdict, CompatVerdict::NarrowingBreaking);
    let ce = &rep.entities[0].counterexample;
    assert_eq!(ce.get("month").map(|s| s.as_str()), Some("2"));
    assert_eq!(ce.get("day").map(|s| s.as_str()), Some("29"));
    let yr: i64 = ce.get("year").unwrap().parse().unwrap();
    assert_eq!(yr % 100, 0);
    assert_ne!(yr % 400, 0);
}

#[test]
fn evolve_matches_by_field_name_and_from_rename_without_field_ids() {
    let v1 = parse(r#"
import std.evolve
@evolve.schema
pub record Order {
    id     Int64
    amount Int64 where self >= 0
}
"#).unwrap();
    let v2_safe = parse(r#"
import std.evolve
@evolve.schema
pub record Order {
    id Int64
    @evolve.from("amount") total_cents Int64 where self >= 0
    note Option[Text] = None
}
"#).unwrap();
    let rep_safe = check_evolution(&v1, &v2_safe);
    assert!(rep_safe.safe_to_release, "name-first @evolve.schema + @evolve.from rename + optional field must be upgrade-safe");
    assert_eq!(rep_safe.entities[0].verdict, CompatVerdict::WideningBackwardSafe);
    assert_eq!(rep_safe.entities[0].added_optional_fields, vec!["note".to_string()]);

    let v2_narrow = parse(r#"
import std.evolve
@evolve.schema
pub record Order {
    id Int64
    @evolve.from("amount") total_cents Int64 where self > 0
}
"#).unwrap();
    let rep_narrow = check_evolution(&v1, &v2_narrow);
    assert!(!rep_narrow.safe_to_release, "narrowing renamed field must be caught by Z3");
    assert_eq!(rep_narrow.entities[0].verdict, CompatVerdict::NarrowingBreaking);
    assert_eq!(rep_narrow.entities[0].counterexample.get("amount").map(|s| s.as_str()), Some("0"));

    // Version-first field base type change (`Int64 -> Text`) caught automatically!
    let v2_type_change = parse(r#"
import std.evolve
@evolve.schema
pub record Order {
    id     Int64
    amount Text
}
"#).unwrap();
    let rep_tc = check_evolution(&v1, &v2_type_change);
    assert!(!rep_tc.safe_to_release, "field type change across versions must be flagged");
    assert_eq!(rep_tc.entities[0].verdict, CompatVerdict::DivergentBreaking);
}

#[test]
fn evolution_lock_ledger_and_expand_contract_sql_codegen() {
    let ws_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let v1 = taut_syntax::load_program_with_imports(
        &ws_root.join("examples/dast_os_kernel/kernel_v1.taut"),
    )
    .unwrap();
    let v2 = taut_syntax::load_program_with_imports(
        &ws_root.join("examples/dast_os_kernel/kernel_v2.taut"),
    )
    .unwrap();
    let ev_rep = check_evolution(&v1, &v2);
    let lock_path = std::env::temp_dir().join(format!("taut_evo_lock_{}.json", std::process::id()));
    let e1 = append_evolution_lock(&lock_path, &ev_rep, "v1", "v2").unwrap();
    let e2 = append_evolution_lock(&lock_path, &ev_rep, "v2", "v3").unwrap();
    assert_eq!(e1.seq, 1);
    assert_eq!(e2.prev_entry_sha256, e1.entry_sha256);
    let _ = std::fs::remove_file(&lock_path);

    let sql = emit_expand_contract_sql(&v1, &v2, &ev_rep);
    assert!(sql.contains("BEGIN TRANSACTION;") && sql.contains("COMMIT;"));
}
