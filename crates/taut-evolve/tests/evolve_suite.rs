use taut_evolve::*;
use taut_syntax::*;

    /// Exercise both public entry points with the same fields, bodies and declarations.
    fn check_both(
        old_fields: &str,
        new_fields: &str,
        helpers: &str,
        up: &str,
        down: &str,
        reup: Option<(&str, &str)>,
        retain: &[String],
        loss: &[String],
    ) -> LensVerification {
        let statements = |old: &str, new: &str, pure: bool| {
            let mut mig_attr = String::new();
            let mut down_attrs = String::new();
            if !pure {
                let reup_kv = if reup.is_some() { ", reup = reup" } else { "" };
                mig_attr = format!(
                    "@evolve.migration(entity = \"E\", from = \"v1\", to = \"v2\", down = down{reup_kv})\n"
                );
                for f in retain {
                    down_attrs.push_str(&format!("@evolve.retain(n.{f})\n"));
                }
                for f in loss {
                    down_attrs.push_str(&format!("@evolve.allow_loss(n.{f})\n"));
                }
            }
            let mut fns = format!(
                "{mig_attr}pub pure fn up(o {old}) {new} {{ {up} }}\n{down_attrs}pub pure fn down(n {new}) {old} {{ {down} }}"
            );
            if let Some((args, body)) = reup {
                fns.push_str(&format!("\npub pure fn reup(o {old}{args}) {new} {{ {body} }}"));
            }
            fns.replace("OLD", old).replace("NEW", new)
        };
        let old = parse(&format!("import std.evolve\n@evolve.schema(\"E\") pub record E {{ {old_fields} }}")).unwrap();
        let new = parse(&format!(
            "import std.evolve\n@evolve.schema(\"E\") pub record E {{ {new_fields} }}\n{helpers}\n{}",
            statements("E@v1", "E@v2", false)
        ))
        .unwrap();
        let report = check_evolution(&old, &new);
        let lens = report.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(
            report.safe_to_release,
            lens.totality_proved && lens.roundtrip_proved && lens.reup_proved.unwrap_or(true)
        );
        let pure = parse(&format!(
            "pub record Old {{ {old_fields} }} pub record New {{ {new_fields} }}
            {helpers} {}",
            statements("Old", "New", true)
        ))
        .unwrap();
        let other = verify_pure_migration_fns(
            &pure,
            "Old",
            "New",
            "up",
            "down",
            reup.map(|_| "reup"),
            retain,
            loss,
        )
        .unwrap();
        assert_eq!(
            (
                lens.totality_proved,
                lens.roundtrip_proved,
                lens.reup_proved
            ),
            (
                other.totality_proved,
                other.roundtrip_proved,
                other.reup_proved
            ),
            "{other:?}"
        );
        lens.clone()
    }

    #[test]
    fn migration_keeps_machine_integer_width() {
        let schema =
            |ty: &str| parse(&format!("import std.evolve\n@evolve.schema(\"E\") pub record E {{ value {ty} }}")).unwrap();
        assert!(!check_evolution(&schema("Int64"), &schema("Int8")).safe_to_release);
        assert!(check_evolution(&schema("Int"), &schema("Int64")).safe_to_release);
        for (domain, valid) in [("self == 256", false), ("self >= 0 && self <= 255", true)] {
            let lens = check_both(
                &format!("value Int64 where {domain}"),
                &format!("value Int64 where {domain}"),
                "",
                "NEW { value = (o.value as UInt8) as Int64 }",
                "OLD { value = n.value }",
                None,
                &[],
                &[],
            );
            assert_eq!(lens.roundtrip_proved, valid, "{lens:?}");
            if !valid {
                assert_eq!(lens.counterexample["value"], "256");
            }
        }
        let lens = check_both(
            "value Int64 where self == 128",
            "value Int64",
            "",
            "NEW { value = (o.value as Int8) as Int64 }",
            "OLD { value = n.value }",
            None,
            &[],
            &[],
        );
        assert!(!lens.roundtrip_proved);
    }

    #[test]
    fn migration_checks_helper_contracts_and_reachable_faults() {
        for (helper, ok) in [
            ("pure fn f(x Int) Int requires x != 3 { x }", false),
            (
                "pure fn f(x Int) Int { let unused = 1 / (x - 3); x }",
                false,
            ),
            (
                "pure fn f(x Int) Int { if x == 3 { x } else { let t = 1 / (x - 3); x } }",
                true,
            ),
            ("pure fn f(x Int where self != 3) Int { x }", false),
            ("pure fn f(x Int) Int { f(x) }", false),
        ] {
            let lens = check_both(
                "value Int where self == 3",
                "value Int",
                helper,
                "NEW { value = f(o.value) }",
                "OLD { value = n.value }",
                None,
                &[],
                &[],
            );
            assert_eq!(lens.totality_proved, ok, "{lens:?}");
        }
        let helper = "pure fn f(x Int) Bool requires x != 3 { true }";
        let v1 = parse("@evolve.schema(\"E\") pub record E { value Int }").unwrap();
        let v2 = parse(&format!(
            "{helper} @evolve.schema(\"E\") pub record E {{ value Int where f(self) }}"
        ))
        .unwrap();
        assert!(!check_evolution(&v1, &v2).safe_to_release);
    }

    #[test]
    fn migration_fresh_symbols_separate_payloads_and_retained_inputs() {
        let fields = "mark Option[Int] mark__some Int";
        let lens = check_both(
            fields,
            fields,
            "",
            "let m = match o.mark { Some(x) => Some(o.mark__some) _ => None }; NEW { mark = m, mark__some = o.mark__some }",
            "OLD { mark = n.mark, mark__some = n.mark__some }",
            None,
            &[],
            &[],
        );
        assert!(!lens.roundtrip_proved);
        let field = "reup_param__retained_note";
        for (expr, ok) in [
            ("retained_note".to_owned(), true),
            (format!("o.{field}"), false),
        ] {
            let lens = check_both(
                &format!("{field} Int"),
                &format!("{field} Int note Int"),
                "",
                &format!("NEW {{ {field} = o.{field}, note = 0 }}"),
                &format!("OLD {{ {field} = n.{field} }}"),
                Some((
                    ", retained_note Int",
                    &format!("NEW {{ {field} = o.{field}, note = {expr} }}"),
                )),
                &["note".into()],
                &[],
            );
            assert_eq!(lens.reup_proved, Some(ok), "{lens:?}");
        }
    }

    #[test]
    fn migration_loss_preserves_domain_and_required_fields_need_a_policy() {
        for (val, valid) in [("-1", false), ("0", true)] {
            let lens = check_both(
                "value Int where self >= 0",
                "value Int",
                "",
                "NEW { value = o.value }",
                &format!("OLD {{ value = {val} }}"),
                Some(("", "NEW { value = o.value }")),
                &[],
                &["value".into()],
            );
            assert_eq!(
                (lens.roundtrip_proved, lens.reup_proved),
                (valid, Some(valid)),
                "{lens:?}"
            );
        }
        // New writers can produce valid V2 rows which were never in the image of up.
        let outside_image = check_both(
            "value Int where self >= 0",
            "value Int",
            "",
            "NEW { value = o.value }",
            "OLD { value = n.value }",
            None,
            &[],
            &[],
        );
        assert!(outside_image.totality_proved && !outside_image.roundtrip_proved);
        for (retain, valid) in [(vec![], false), (vec!["note".into()], true)] {
            let lens = check_both(
                "value Int",
                "value Int note Int",
                "",
                "NEW { value = o.value, note = 0 }",
                "OLD { value = n.value }",
                None,
                &retain,
                &[],
            );
            assert_eq!(lens.roundtrip_proved, valid);
        }
    }

    #[test]
    fn rejects_missing_archive_lossy_rollback_with_zero_counterexample() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Exact ADR-0002 counterexample: `up` maps 0 -> 1 but omits the archive (`None` in both branches).
        let v2_lossy = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, None)
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }
@evolve.retain(new.note)
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
"#,
        )
        .unwrap();

        let rep = check_evolution(&v1, &v2_lossy);
        assert!(
            !rep.safe_to_release,
            "omitting archive for 0 -> 1 upgrade MUST block release, got {:?}",
            rep
        );
        let lens = rep.entities[0]
            .lens_verified
            .as_ref()
            .expect("expected lens verification");
        assert!(lens.totality_proved, "up() still produces valid v2");
        assert!(
            !lens.roundtrip_proved,
            "lossy rollback MUST fail roundtrip_proved: {:?}",
            lens
        );
        assert_eq!(
            lens.counterexample.get("amount").map(|s| s.as_str()),
            Some("0"),
            "expected counterexample pointing to old amount = 0, got {:?}",
            lens.counterexample
        );
    }

    #[test]
    fn rejects_wrong_archive_payload_and_checks_archive_invariants() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Case A: archive has `where self == 0` and `up` writes `original_amount = 99` -> fails BOTH Law 1 and Law 2!
        let v2_bad_arch_inv = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = 99 }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
"#,
        )
        .unwrap();
        let rep_a = check_evolution(&v1, &v2_bad_arch_inv);
        assert!(!rep_a.safe_to_release);
        let lens_a = rep_a.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_a.totality_proved, "archive invariant violation must fail Law 1");
        assert!(!lens_a.roundtrip_proved, "wrong archive value must fail Law 2");
        assert_eq!(lens_a.counterexample.get("amount").map(|s| s.as_str()), Some("0"));

        // Case B: unconstrained archive field, `up` still stores wrong value `99` -> Law 1 passes, Law 2 catches `amount = 0`!
        let v2_bad_arch_rt = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = 99 }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
"#,
        )
        .unwrap();
        let rep_b = check_evolution(&v1, &v2_bad_arch_rt);
        assert!(!rep_b.safe_to_release);
        let lens_b = rep_b.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_b.totality_proved);
        assert!(!lens_b.roundtrip_proved);
        assert_eq!(lens_b.counterexample.get("amount").map(|s| s.as_str()), Some("0"));
    }

    #[test]
    fn checks_all_fields_renamed_fields_and_arbitrary_param_names() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Invoice")
pub record Invoice {
    id    Int64
    total Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Positive control: non-"amount" renamed field + extra `id` field + custom param names `src`/`dst`/`saved`.
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("billing.Invoice")
pub record Invoice {
    id Int64
    @evolve.from("total") total_cents Int64 where self > 0
}

@evolve.archive
pub record ZeroTotal {
        orig Int64 where self == 0
    }
@evolve.migration(entity = "Invoice", from = "v1", to = "v2", down = down)
pub pure fn up(src Invoice@v1) (Invoice@v2, Option[ZeroTotal]) {
        if src.total == 0 {
            (Invoice@v2 { id = src.id, total_cents = 1 }, Some(ZeroTotal { orig = src.total }))
        } else {
            (Invoice@v2 { id = src.id, total_cents = src.total }, None)
        }
    }
pub pure fn down(dst Invoice@v2, saved Option[ZeroTotal]) Invoice@v1 {
        match saved {
            Some(z) if dst.total_cents == 1 => Invoice@v1 { id = dst.id, total = z.orig }
            _ => Invoice@v1 { id = dst.id, total = dst.total_cents }
        }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(rep_ok.safe_to_release, "valid multi-field renamed lens must pass: {:?}", rep_ok);
        let lens_ok = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_ok.totality_proved && lens_ok.roundtrip_proved);

        // Negative control: `up()` corrupts `id = 0` while `total_cents` round-trips cleanly!
        let v2_corrupt_id = parse(
            r#"
import std.evolve
@evolve.schema("billing.Invoice")
pub record Invoice {
    id Int64
    @evolve.from("total") total_cents Int64 where self > 0
}

@evolve.archive
pub record ZeroTotal {
        orig Int64 where self == 0
    }
@evolve.migration(entity = "Invoice", from = "v1", to = "v2", down = down)
pub pure fn up(src Invoice@v1) (Invoice@v2, Option[ZeroTotal]) {
        if src.total == 0 {
            (Invoice@v2 { id = 0, total_cents = 1 }, Some(ZeroTotal { orig = src.total }))
        } else {
            (Invoice@v2 { id = 0, total_cents = src.total }, None)
        }
    }
pub pure fn down(dst Invoice@v2, saved Option[ZeroTotal]) Invoice@v1 {
        match saved {
            Some(z) if dst.total_cents == 1 => Invoice@v1 { id = dst.id, total = z.orig }
            _ => Invoice@v1 { id = dst.id, total = dst.total_cents }
        }
    }
"#,
        )
        .unwrap();
        let rep_bad = check_evolution(&v1, &v2_corrupt_id);
        assert!(!rep_bad.safe_to_release, "corrupting `id` must block release");
        let lens_bad = rep_bad.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_bad.roundtrip_proved, "corrupting `id` must fail Law 2");
        assert!(
            lens_bad.counterexample.contains_key("id"),
            "expected counterexample with non-zero `id`, got {:?}",
            lens_bad.counterexample
        );
    }

    #[test]
    fn respects_match_arm_order_exhaustiveness_and_widening_broken_lens() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Swapped match arms: wildcard `_` comes BEFORE `Some(a)` -> `Some(a)` is dead -> loses 0!
        let v2_swapped = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            _ => Order@v1 { amount = new.amount }
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
        }
    }
"#,
        )
        .unwrap();
        let rep_sw = check_evolution(&v1, &v2_swapped);
        assert!(!rep_sw.safe_to_release);
        let lens_sw = rep_sw.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_sw.roundtrip_proved);
        assert_eq!(lens_sw.counterexample.get("amount").map(|s| s.as_str()), Some("0"));

        // Widening schema with a BROKEN declared lens (missing `retain(new.note)`) MUST NOT pass!
        let v1_strict = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}
"#,
        )
        .unwrap();
        let v2_wide_broken_lens = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) Order@v2 {
        Order@v2 { amount = old.amount, note = None }
    }
pub pure fn down(new Order@v2) Order@v1 {
        Order@v1 { amount = new.amount }
    }
"#,
        )
        .unwrap();
        let rep_wb = check_evolution(&v1_strict, &v2_wide_broken_lens);
        assert!(
            !rep_wb.safe_to_release,
            "WideningBackwardSafe must NOT bypass a declared lens missing retain(note): {:?}",
            rep_wb
        );
    }

    #[test]
    fn verifies_option_a_reup_retains_new_fields_and_preserves_v1_writes() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Positive control: `reup` preserves BOTH `retained_note` (Option[Text]) AND v1's updated `current.amount`!
        let v2_good_reup = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }
@evolve.retain(new.note)
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
pub pure fn reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero]) (Order@v2, Option[LegacyZero]) {
        if current.amount == 0 {
            (Order@v2 { amount = 1, note = retained_note }, Some(LegacyZero { original_amount = current.amount }))
        } else {
            (Order@v2 { amount = current.amount, note = retained_note }, None)
        }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_good_reup);
        assert!(rep_ok.safe_to_release, "valid Option A reup must pass: {:?}", rep_ok);
        let lens_ok = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_ok.reup_proved, Some(true), "{:?}", lens_ok.details);

        // Negative control 1: `reup` silently drops `retained_note` (sets `note = None`)!
        let v2_drops_note = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }
@evolve.retain(new.note)
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
pub pure fn reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero]) (Order@v2, Option[LegacyZero]) {
        if current.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = current.amount }))
        } else {
            (Order@v2 { amount = current.amount, note = None }, None)
        }
    }
"#,
        )
        .unwrap();
        let rep_drop = check_evolution(&v1, &v2_drops_note);
        assert!(!rep_drop.safe_to_release, "reup dropping retained_note must block release");
        assert_eq!(
            rep_drop.entities[0].lens_verified.as_ref().unwrap().reup_proved,
            Some(false)
        );

        // Negative control 2: `reup` clobbers v1's updated `amount = 5` back to `1`!
        let v2_clobbers_v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }
@evolve.retain(new.note)
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
pub pure fn reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero]) (Order@v2, Option[LegacyZero]) {
        (Order@v2 { amount = 1, note = retained_note }, Some(LegacyZero { original_amount = 0 }))
    }
"#,
        )
        .unwrap();
        let rep_clobber = check_evolution(&v1, &v2_clobbers_v1);
        assert!(!rep_clobber.safe_to_release, "reup clobbering v1 write must block release");
        assert_eq!(
            rep_clobber.entities[0].lens_verified.as_ref().unwrap().reup_proved,
            Some(false)
        );
    }

    #[test]
    fn verifies_adr0002_pure_fn_migration_with_enum_archive() {
        let prog_ok = parse(
            r#"
pub record OrderV1 {
    amount Int64 where self >= 0
}

pub record OrderV2 {
    amount Int64 where self > 0
}

pub enum Archive {
    WasZero
    Unchanged
}

pub pure fn upgrade(old OrderV1) (OrderV2, Archive) {
    if old.amount == 0 {
        (OrderV2 { amount = 1 }, WasZero)
    } else {
        (OrderV2 { amount = old.amount }, Unchanged)
    }
}

pub pure fn downgrade(cur OrderV2, mark Archive) OrderV1 {
    match mark {
        WasZero if cur.amount == 1 => OrderV1 { amount = 0 }
        _ => OrderV1 { amount = cur.amount }
    }
}
"#,
        )
        .unwrap();

        let ok = verify_pure_migration_fns(
            &prog_ok,
            "OrderV1",
            "OrderV2",
            "upgrade",
            "downgrade",
            None,
            &[],
            &[],
        )
        .unwrap();
        assert!(ok.totality_proved && ok.roundtrip_proved, "{:?}", ok);

        // Negative control: `upgrade` omits `WasZero` (returns `Unchanged` for `amount == 0`) -> MUST fail with `amount = 0`!
        let prog_lossy = parse(
            r#"
pub record OrderV1 {
    amount Int64 where self >= 0
}

pub record OrderV2 {
    amount Int64 where self > 0
}

pub enum Archive {
    WasZero
    Unchanged
}

pub pure fn upgrade(old OrderV1) (OrderV2, Archive) {
    if old.amount == 0 {
        (OrderV2 { amount = 1 }, Unchanged)
    } else {
        (OrderV2 { amount = old.amount }, Unchanged)
    }
}

pub pure fn downgrade(cur OrderV2, mark Archive) OrderV1 {
    match mark {
        WasZero if cur.amount == 1 => OrderV1 { amount = 0 }
        _ => OrderV1 { amount = cur.amount }
    }
}
"#,
        )
        .unwrap();

        let bad = verify_pure_migration_fns(
            &prog_lossy,
            "OrderV1",
            "OrderV2",
            "upgrade",
            "downgrade",
            None,
            &[],
            &[],
        )
        .unwrap();
        assert!(bad.totality_proved);
        assert!(!bad.roundtrip_proved, "lossy enum archive must fail roundtrip: {:?}", bad);
        assert_eq!(bad.counterexample.get("amount").map(|s| s.as_str()), Some("0"));
    }

    #[test]
    fn fails_closed_on_unencodable_predicate_and_div_by_zero_in_lens() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Division by `old.amount` in `up` when `old.amount == 0` -> MUST fail Law 1!
        let v2_div0 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) Order@v2 {
        Order@v2 { amount = 10 / old.amount }
    }
pub pure fn down(new Order@v2) Order@v1 {
        Order@v1 { amount = new.amount }
    }
"#,
        )
        .unwrap();
        let rep = check_evolution(&v1, &v2_div0);
        assert!(!rep.safe_to_release);
        let lens = rep.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens.totality_proved, "division by zero in up() must fail Law 1");
        assert_eq!(lens.counterexample.get("amount").map(|s| s.as_str()), Some("0"));

        // Undefined predicate function in v2 -> MUST fail closed (NOT silently drop predicate)!
        let v2_undef_pred = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where unknown_validator(self)
}
"#,
        )
        .unwrap();
        let rep_u = check_evolution(&v1, &v2_undef_pred);
        assert!(
            !rep_u.safe_to_release && !rep_u.entities[0].upgrade_safe,
            "undefined predicate must fail closed, got {:?}",
            rep_u
        );

        // `None` arm BEFORE `Some(a)` arm in `down()` is valid and MUST pass!
        let v2_none_first = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            None => Order@v1 { amount = new.amount }
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
"#,
        )
        .unwrap();
        let rep_nf = check_evolution(&v1, &v2_none_first);
        assert!(rep_nf.safe_to_release, "valid None-first match in down() must pass: {:?}", rep_nf);
    }

    #[test]
    fn p0_1_deleted_enum_variant_rejected_with_and_without_lens() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Mode {
    Legacy,
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}
"#,
        )
        .unwrap();

        // 1. Without a lens, deleting `Legacy` MUST be `NarrowingBreaking` (NOT `HotfixCompatible`)
        //    and report `mode = Legacy` as the counterexample.
        let v2_no_lens = parse(
            r#"
import std.evolve
pub enum Mode {
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}
"#,
        )
        .unwrap();
        let rep_no_lens = check_evolution(&v1, &v2_no_lens);
        assert!(
            !rep_no_lens.safe_to_release,
            "deleting enum variant without lens must block release: {:?}",
            rep_no_lens
        );
        let ent = &rep_no_lens.entities[0];
        assert_eq!(ent.verdict, CompatVerdict::NarrowingBreaking, "{:?}", ent);
        assert!(!ent.upgrade_safe);
        assert_eq!(
            ent.counterexample.get("mode").map(String::as_str),
            Some("Legacy"),
            "counterexample must identify removed V1 variant `Legacy`: {:?}",
            ent.counterexample
        );

        // 2. With a lossy lens where both `up` and `down` always return `Current`:
        //    MUST reject release and report `mode = Legacy` cannot round-trip.
        let v2_lossy_lens = parse(
            r#"
import std.evolve
pub enum Mode {
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) Item@v2 {
        Item@v2 { mode = Mode.Current }
    }
pub pure fn down(new Item@v2) Item@v1 {
        Item@v1 { mode = Mode.Current }
    }
"#,
        )
        .unwrap();
        let rep_lossy = check_evolution(&v1, &v2_lossy_lens);
        assert!(
            !rep_lossy.safe_to_release,
            "lossy enum lens must block release: {:?}",
            rep_lossy
        );
        let lens_lossy = rep_lossy.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_lossy.totality_proved, "{:?}", lens_lossy);
        assert!(
            !lens_lossy.roundtrip_proved,
            "roundtrip must fail when `Legacy` collapses to `Current`: {:?}",
            lens_lossy
        );
        assert_eq!(
            lens_lossy.counterexample.get("mode").map(String::as_str),
            Some("Legacy"),
            "counterexample must point to unrecoverable `Legacy`: {:?}",
            lens_lossy
        );

        // 3. `up` returning the deleted variant `Legacy` in V2 MUST fail Law 1 (totality).
        let v2_illegal_up = parse(
            r#"
import std.evolve
pub enum Mode {
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) Item@v2 {
        Item@v2 { mode = old.mode }
    }
pub pure fn down(new Item@v2) Item@v1 {
        Item@v1 { mode = new.mode }
    }
"#,
        )
        .unwrap();
        let rep_illegal = check_evolution(&v1, &v2_illegal_up);
        assert!(!rep_illegal.safe_to_release);
        let lens_illegal = rep_illegal.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            !lens_illegal.totality_proved,
            "passing deleted variant `Legacy` into V2 must fail Law 1: {:?}",
            lens_illegal
        );
        assert_eq!(
            lens_illegal.counterexample.get("mode").map(String::as_str),
            Some("Legacy")
        );

        // 4. Positive control: archiving `Legacy` and restoring `Mode.Legacy` on `down` MUST pass!
        let v2_archived = parse(
            r#"
import std.evolve
pub enum Mode {
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}

@evolve.archive
pub record WasLegacy {
        preserved Bool where self == true
    }
@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) (Item@v2, Option[WasLegacy]) {
        match old.mode {
            Legacy => (Item@v2 { mode = Mode.Current }, Some(WasLegacy { preserved = true }))
            Current => (Item@v2 { mode = Mode.Current }, None)
        }
    }
pub pure fn down(new Item@v2, arch Option[WasLegacy]) Item@v1 {
        match arch {
            Some(_) => Item@v1 { mode = Mode.Legacy }
            None => Item@v1 { mode = new.mode }
        }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_archived);
        assert!(
            rep_ok.safe_to_release,
            "archive-preserving enum migration must pass: {:?}",
            rep_ok
        );
        let lens_ok = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_ok.totality_proved && lens_ok.roundtrip_proved, "{:?}", lens_ok);
    }

    #[test]
    fn p0_2_nested_refinements_in_option_and_unmodeled_payloads() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Box")
pub record Box {
    @evolve.field(1) id Int64 where self >= 0
}
"#,
        )
        .unwrap();

        let make_v2 = |x_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub type Positive = Int64 where self > 0

@evolve.schema("cfg.Box")
pub record Box {{
    @evolve.field(1) id Int64 where self >= 0
    @evolve.field(2) x  Option[Positive] = None
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(old Box@v1) Box@v2 {{
        Box@v2 {{ id = old.id, x = {x_expr} }}
    }}
@evolve.retain(new.x)
pub pure fn down(new Box@v2) Box@v1 {{
        Box@v1 {{ id = new.id }}
    }}
"#
            ))
            .unwrap()
        };

        // `Some(0)` violates `Positive = Int64 where self > 0` -> MUST reject!
        let rep_zero = check_evolution(&v1, &make_v2("Some(0)"));
        assert!(
            !rep_zero.safe_to_release,
            "Some(0) for Option[Positive] must be rejected: {:?}",
            rep_zero
        );
        let lens_zero = rep_zero.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            !lens_zero.totality_proved,
            "Some(0) must fail totality: {:?}",
            lens_zero
        );

        // `Some(1)` satisfies `Positive` -> MUST pass!
        let rep_one = check_evolution(&v1, &make_v2("Some(1)"));
        assert!(
            rep_one.safe_to_release,
            "Some(1) for Option[Positive] must pass: {:?}",
            rep_one
        );
        let lens_one = rep_one.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_one.totality_proved && lens_one.roundtrip_proved);

        // `None` satisfies `Option[Positive]` -> MUST pass!
        let rep_none = check_evolution(&v1, &make_v2("None"));
        assert!(
            rep_none.safe_to_release,
            "None for Option[Positive] must pass: {:?}",
            rep_none
        );
        let lens_none = rep_none.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_none.totality_proved && lens_none.roundtrip_proved);

        // Unmodeled payload (`Option[Float64]` and `Option[List[Int64]]`) MUST fail closed!
        for unmodeled_ty in ["Option[Float64]", "Option[List[Int64]]"] {
            let v2_unmodeled = parse(&format!(
                r#"
import std.evolve
@evolve.schema("cfg.Box")
pub record Box {{
    @evolve.field(1) id Int64 where self >= 0
    @evolve.field(2) x  {unmodeled_ty} = None
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(old Box@v1) Box@v2 {{
        Box@v2 {{ id = old.id, x = None }}
    }}
@evolve.retain(new.x)
pub pure fn down(new Box@v2) Box@v1 {{
        Box@v1 {{ id = new.id }}
    }}
"#
            ))
            .unwrap();
            let rep_unm = check_evolution(&v1, &v2_unmodeled);
            assert!(
                !rep_unm.safe_to_release,
                "unmodeled payload `{unmodeled_ty}` must fail closed: {:?}",
                rep_unm
            );
            let lens_unm = rep_unm.entities[0].lens_verified.as_ref().unwrap();
            assert!(
                !lens_unm.totality_proved,
                "unmodeled payload `{unmodeled_ty}` must return unproved: {:?}",
                lens_unm
            );
        }

        // Without lens: narrowing `Option[Int64]` -> `Option[Positive]` MUST be `NarrowingBreaking`!
        let v1_opt = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Opt")
pub record Opt {
    @evolve.field(1) x Option[Int64]
}
"#,
        )
        .unwrap();
        let v2_opt = parse(
            r#"
import std.evolve
pub type Positive = Int64 where self > 0
@evolve.schema("cfg.Opt")
pub record Opt {
    @evolve.field(1) x Option[Positive]
}
"#,
        )
        .unwrap();
        let rep_opt = check_evolution(&v1_opt, &v2_opt);
        assert!(!rep_opt.safe_to_release, "{:?}", rep_opt);
        assert_eq!(rep_opt.entities[0].verdict, CompatVerdict::NarrowingBreaking);
    }

    #[test]
    fn p1_3_signature_mismatch_rejected_before_solving() {
        // Exact reviewer reproducer: `up(o Other)` where `Other.value >= 5` registered as `V1 -> V2`
        // where `V1.value >= 0` MUST return Err before invoking Z3!
        let prog_wrong_up_param = parse(
            r#"
pub record V1 {
    value Int64 where self >= 0
}
pub record Other {
    value Int64 where self >= 5
}
pub record V2 {
    value Int64 where self >= 5
}

pub pure fn up(o Other) V2 {
    V2 { value = o.value }
}

pub pure fn down(n V2) V1 {
    V1 { value = n.value }
}
"#,
        )
        .unwrap();
        let err = verify_pure_migration_fns(
            &prog_wrong_up_param,
            "V1",
            "V2",
            "up",
            "down",
            None,
            &[],
            &[],
        )
        .expect_err("registering up(o Other) as V1 -> V2 must fail signature validation");
        assert!(
            err.contains("V1") && err.contains("Other"),
            "unexpected error: {err}"
        );

        // Mismatched `down` return type and mismatched archive type MUST also return Err!
        let prog_wrong_archive = parse(
            r#"
pub record V1 { value Int64 where self >= 0 }
pub record V2 { value Int64 where self > 0 }
pub record ArchA { orig Int64 }
pub record ArchB { orig Int64 }

pub pure fn up(o V1) (V2, Option[ArchA]) {
    if o.value == 0 {
        (V2 { value = 1 }, Some(ArchA { orig = 0 }))
    } else {
        (V2 { value = o.value }, None)
    }
}

pub pure fn down(n V2, a Option[ArchB]) V1 {
    V1 { value = n.value }
}
"#,
        )
        .unwrap();
        let err_arch = verify_pure_migration_fns(
            &prog_wrong_archive,
            "V1",
            "V2",
            "up",
            "down",
            None,
            &[],
            &[],
        )
        .expect_err("mismatched archive type between up and down must fail before solving");
        assert!(
            err_arch.contains("ArchA") && err_arch.contains("ArchB"),
            "unexpected error: {err_arch}"
        );

        // Wrong `reup` parameter type MUST also return Err!
        let prog_wrong_reup = parse(
            r#"
pub record V1 { value Int64 }
pub record Other { value Int64 where self >= 5 }
pub record V2 { value Int64 note Option[Text] }

pub pure fn up(o V1) V2 {
    V2 { value = o.value, note = None }
}
pub pure fn down(n V2) V1 {
    V1 { value = n.value }
}
pub pure fn reup(cur Other, retained_note Option[Text]) V2 {
    V2 { value = cur.value, note = retained_note }
}
"#,
        )
        .unwrap();
        let err_reup = verify_pure_migration_fns(
            &prog_wrong_reup,
            "V1",
            "V2",
            "up",
            "down",
            Some("reup"),
            &["note".into()],
            &[],
        )
        .expect_err("wrong reup first parameter type must fail before solving");
        assert!(
            err_reup.contains("V1") && err_reup.contains("Other"),
            "unexpected error: {err_reup}"
        );

        // Evolution block with wrong parameter type (`up(old Other)`) MUST also fail cleanly!
        let v1_evo = parse("@evolve.schema(\"E\") pub record E { value Int64 where self >= 0 }").unwrap();
        let v2_evo_bad_sig = parse(
            r#"
import std.evolve
pub record Other { value Int64 where self >= 5 }
@evolve.schema("E") pub record E { value Int64 where self >= 5 }
@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old Other) E@v2 { E@v2 { value = old.value } }
pub pure fn down(new E@v2) E@v1 { E@v1 { value = new.value } }
"#,
        )
        .unwrap();
        let rep_bad_sig = check_evolution(&v1_evo, &v2_evo_bad_sig);
        assert!(!rep_bad_sig.safe_to_release);
        let lens_bad = rep_bad_sig.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_bad.totality_proved && !lens_bad.roundtrip_proved);
        assert!(
            lens_bad
                .details
                .iter()
                .any(|d| d.contains("Signature check FAILED")),
            "{:?}",
            lens_bad.details
        );
    }

    #[test]
    fn round2_1_enum_variant_where_predicate_enforced() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Sensor {
    Reading { value Int },
}

@evolve.schema("iot.Sample")
pub record Sample {
    @evolve.field(1) s Sensor
}
"#,
        )
        .unwrap();

        // 1. Without lens: adding variant-level `where value > 0` MUST be NarrowingBreaking!
        let v2_no_lens = parse(
            r#"
import std.evolve
pub enum Sensor {
    Reading { value Int } where value > 0,
}

@evolve.schema("iot.Sample")
pub record Sample {
    @evolve.field(1) s Sensor
}
"#,
        )
        .unwrap();
        let rep_no_lens = check_evolution(&v1, &v2_no_lens);
        assert!(
            !rep_no_lens.safe_to_release,
            "tightening enum variant where predicate must block release: {:?}",
            rep_no_lens
        );
        assert_eq!(
            rep_no_lens.entities[0].verdict,
            CompatVerdict::NarrowingBreaking,
            "{:?}",
            rep_no_lens.entities[0]
        );

        // 2. With copy-through up/down lens: MUST fail Law 1 (totality)!
        let v2_copy_lens = parse(
            r#"
import std.evolve
pub enum Sensor {
    Reading { value Int } where value > 0,
}

@evolve.schema("iot.Sample")
pub record Sample {
    @evolve.field(1) s Sensor
}

@evolve.migration(entity = "Sample", from = "v1", to = "v2", down = down)
pub pure fn up(old Sample@v1) Sample@v2 {
        Sample@v2 { s = old.s }
    }
pub pure fn down(new Sample@v2) Sample@v1 {
        Sample@v1 { s = new.s }
    }
"#,
        )
        .unwrap();
        let rep_copy = check_evolution(&v1, &v2_copy_lens);
        assert!(!rep_copy.safe_to_release, "{:?}", rep_copy);
        let lens_copy = rep_copy.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            !lens_copy.totality_proved,
            "copying Reading(0) into variant with `where value > 0` must fail Law 1: {:?}",
            lens_copy
        );

        // 3. Positive control: archiving non-positive values and restoring them in `down` MUST pass!
        let v2_archived = parse(
            r#"
import std.evolve
pub enum Sensor {
    Reading { value Int } where value > 0,
}

@evolve.schema("iot.Sample")
pub record Sample {
    @evolve.field(1) s Sensor
}

@evolve.archive
pub record NonPosReading {
        orig Int where self <= 0
    }
@evolve.migration(entity = "Sample", from = "v1", to = "v2", down = down)
pub pure fn up(old Sample@v1) (Sample@v2, Option[NonPosReading]) {
        match old.s {
            Reading(v) => {
                if v <= 0 {
                    (Sample@v2 { s = Reading(1) }, Some(NonPosReading { orig = v }))
                } else {
                    (Sample@v2 { s = Reading(v) }, None)
                }
            }
        }
    }
pub pure fn down(new Sample@v2, arch Option[NonPosReading]) Sample@v1 {
        match new.s {
            Reading(v) => match arch {
                Some(a) if v == 1 => Sample@v1 { s = Reading(a.orig) }
                _ => Sample@v1 { s = Reading(v) }
            }
        }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_archived);
        assert!(
            rep_ok.safe_to_release,
            "archive-preserving variant where migration must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round2_2_option_empty_enum_does_not_vacuously_prove_other_fields() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Rec")
pub record Rec {
    @evolve.field(1) val    Int
    @evolve.field(2) marker Option[Void]
}
"#,
        )
        .unwrap();

        // 1. Without lens: narrowing `val` to `val > 0` MUST be NarrowingBreaking (NOT HotfixCompatible)!
        let v2_no_lens = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Rec")
pub record Rec {
    @evolve.field(1) val    Int where self > 0
    @evolve.field(2) marker Option[Void]
}
"#,
        )
        .unwrap();
        let rep_no_lens = check_evolution(&v1, &v2_no_lens);
        assert!(
            !rep_no_lens.safe_to_release,
            "Option[Void] must not make val > 0 vacuously true: {:?}",
            rep_no_lens
        );
        assert_eq!(
            rep_no_lens.entities[0].verdict,
            CompatVerdict::NarrowingBreaking,
            "{:?}",
            rep_no_lens.entities[0]
        );
        assert_eq!(
            rep_no_lens.entities[0]
                .counterexample
                .get("marker")
                .map(String::as_str),
            Some("None"),
            "{:?}",
            rep_no_lens.entities[0].counterexample
        );

        // 2. With lossy lens hardcoding `val = 1` in both `up` and `down`: MUST fail Law 2!
        let v2_lossy = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Rec")
pub record Rec {
    @evolve.field(1) val    Int where self > 0
    @evolve.field(2) marker Option[Void]
}

@evolve.migration(entity = "Rec", from = "v1", to = "v2", down = down)
pub pure fn up(old Rec@v1) Rec@v2 {
        Rec@v2 { val = 1, marker = None }
    }
pub pure fn down(new Rec@v2) Rec@v1 {
        Rec@v1 { val = 1, marker = None }
    }
"#,
        )
        .unwrap();
        let rep_lossy = check_evolution(&v1, &v2_lossy);
        assert!(!rep_lossy.safe_to_release, "{:?}", rep_lossy);
        let lens = rep_lossy.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens.totality_proved, "{:?}", lens);
        assert!(
            !lens.roundtrip_proved,
            "lossy val=1 lens with Option[Void] must fail Law 2: {:?}",
            lens
        );
        assert_eq!(
            lens.counterexample.get("marker").map(String::as_str),
            Some("None")
        );

        // 3. Result[Void, Int] must also keep `Err(v)` satisfiable and NOT vacate `val > 0`.
        let v1_res = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Res")
pub record Res {
    @evolve.field(1) val Int
    @evolve.field(2) r   Result[Void, Int]
}
"#,
        )
        .unwrap();
        let v2_res = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Res")
pub record Res {
    @evolve.field(1) val Int where self > 0
    @evolve.field(2) r   Result[Void, Int]
}
"#,
        )
        .unwrap();
        let rep_res = check_evolution(&v1_res, &v2_res);
        assert!(!rep_res.safe_to_release, "{:?}", rep_res);
        assert_eq!(
            rep_res.entities[0].verdict,
            CompatVerdict::NarrowingBreaking
        );
    }

    #[test]
    fn round2_3_v2_archive_cannot_shadow_v1_record_of_same_name() {
        let v1 = parse(
            r#"
import std.evolve
pub record Payload {
    v Int
}

@evolve.schema("msg.Envelope")
pub record Envelope {
    @evolve.field(1) p Payload
}
"#,
        )
        .unwrap();

        let make_v2 = |arch_name: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("msg.Envelope")
pub record Envelope {{
    @evolve.field(1) v Int where self >= 0
}}

@evolve.migration(entity = "Envelope", from = "v1", to = "v2", down = down)
pub pure fn up(old Envelope@v1) (Envelope@v2, Option[{arch_name}]) {{
        (Envelope@v2 {{ v = old.p.v }}, None)
    }}
pub pure fn down(new Envelope@v2, arch Option[{arch_name}]) Envelope@v1 {{
        Envelope@v1 {{ p = Payload {{ v = new.v }} }}
    }}
"#
            ))
            .unwrap()
        };

        // Both colliding name `Payload` AND non-colliding `Snapshot` MUST reject negative `old.p.v`!
        for arch_name in ["Payload", "Snapshot"] {
            let rep = check_evolution(&v1, &make_v2(arch_name));
            assert!(
                !rep.safe_to_release,
                "archive `{arch_name}` must not shadow V1 record `Payload`: {:?}",
                rep
            );
            let lens = rep.entities[0].lens_verified.as_ref().unwrap();
            assert!(
                !lens.totality_proved,
                "copying unconstrained V1 Payload.v into v >= 0 must fail Law 1 (archive={arch_name}): {:?}",
                lens
            );
        }
    }

    #[test]
    fn round2_4_nested_record_stable_slot_renaming_and_swap() {
        // 1. Swapping field names across stable slots `@evolve.field(1)` and `@evolve.field(2)` MUST reject!
        let v1_swap = parse(
            r#"
import std.evolve
pub record Inner {
    @evolve.field(1) a Int where self > 0
    @evolve.field(2) b Int
}

@evolve.schema("nest.Outer")
pub record Outer {
    @evolve.field(1) inner Inner
}
"#,
        )
        .unwrap();
        let v2_swap = parse(
            r#"
import std.evolve
pub record Inner {
    @evolve.field(1) b Int
    @evolve.field(2) a Int where self > 0
}

@evolve.schema("nest.Outer")
pub record Outer {
    @evolve.field(1) inner Inner
}
"#,
        )
        .unwrap();
        let rep_swap = check_evolution(&v1_swap, &v2_swap);
        assert!(
            !rep_swap.safe_to_release,
            "swapping nested record slots 1 and 2 must block release: {:?}",
            rep_swap
        );
        assert_eq!(
            rep_swap.entities[0].verdict,
            CompatVerdict::DivergentBreaking,
            "{:?}",
            rep_swap.entities[0]
        );

        // 2. Renaming a single nested field while preserving `@evolve.field(1)` and constraint MUST pass!
        let v1_rename = parse(
            r#"
import std.evolve
pub record Inner {
    @evolve.field(1) old_a Int where self > 0
}

@evolve.schema("nest.Outer")
pub record Outer {
    @evolve.field(1) inner Inner
}
"#,
        )
        .unwrap();
        let v2_rename = parse(
            r#"
import std.evolve
pub record Inner {
    @evolve.field(1) new_a Int where self > 0
}

@evolve.schema("nest.Outer")
pub record Outer {
    @evolve.field(1) inner Inner
}
"#,
        )
        .unwrap();
        let rep_rename = check_evolution(&v1_rename, &v2_rename);
        assert!(
            rep_rename.safe_to_release,
            "renaming nested field with stable @evolve.field(1) must succeed: {:?}",
            rep_rename
        );
        assert_eq!(
            rep_rename.entities[0].verdict,
            CompatVerdict::HotfixCompatible,
            "{:?}",
            rep_rename.entities[0]
        );
    }

    #[test]
    fn round2_5_reup_param_plan_shared_between_signature_and_law3b() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) amount Int where self >= 0
}
"#,
        )
        .unwrap();

        let make_v2 = |flag_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("cfg.Item")
pub record Item {{
    @evolve.field(1) amount Int where self > 0
    @evolve.field(2) flag   Int = 0
}}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Item@v1) (Item@v2, Int) {{
        if old.amount == 0 {{
            (Item@v2 {{ amount = 1, flag = 0 }}, 0)
        }} else {{
            (Item@v2 {{ amount = old.amount, flag = 0 }}, 1)
        }}
    }}
@evolve.retain(new.flag)
pub pure fn down(new Item@v2, arch Int) Item@v1 {{
        if arch == 0 && new.amount == 1 {{
            Item@v1 {{ amount = 0 }}
        }} else {{
            Item@v1 {{ amount = new.amount }}
        }}
    }}
pub pure fn reup(current Item@v1, prev_arch Int, retained_flag Int) (Item@v2, Int) {{
        if current.amount == 0 {{
            (Item@v2 {{ amount = 1, flag = {flag_expr} }}, 0)
        }} else {{
            (Item@v2 {{ amount = current.amount, flag = {flag_expr} }}, 1)
        }}
    }}
"#
            ))
            .unwrap()
        };

        // Buggy `flag = prev_arch` MUST FAIL Law 3b (previously falsely proved true)!
        let rep_buggy = check_evolution(&v1, &make_v2("prev_arch"));
        assert!(
            !rep_buggy.safe_to_release,
            "clobbering retained_flag with prev_arch must be rejected: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(
            lens_buggy.reup_proved,
            Some(false),
            "flag = prev_arch must fail reup: {:?}",
            lens_buggy
        );

        // Correct `flag = retained_flag` MUST PASS Law 3b (previously falsely rejected)!
        let rep_good = check_evolution(&v1, &make_v2("retained_flag"));
        assert!(
            rep_good.safe_to_release,
            "preserving retained_flag must pass: {:?}",
            rep_good
        );
        let lens_good = rep_good.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(
            lens_good.reup_proved,
            Some(true),
            "flag = retained_flag must pass reup: {:?}",
            lens_good
        );

        // Ambiguous unnamed params `(current, a Int, b Int)` where both archive and retained
        // field have type `Int` MUST fail signature validation before Z3!
        let v2_ambig = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) amount Int where self > 0
    @evolve.field(2) flag   Int = 0
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Item@v1) (Item@v2, Int) {
        if old.amount == 0 {
            (Item@v2 { amount = 1, flag = 0 }, 0)
        } else {
            (Item@v2 { amount = old.amount, flag = 0 }, 1)
        }
    }
@evolve.retain(new.flag)
pub pure fn down(new Item@v2, arch Int) Item@v1 {
        if arch == 0 && new.amount == 1 {
            Item@v1 { amount = 0 }
        } else {
            Item@v1 { amount = new.amount }
        }
    }
pub pure fn reup(current Item@v1, a Int, b Int) (Item@v2, Int) {
        if current.amount == 0 {
            (Item@v2 { amount = 1, flag = b }, 0)
        } else {
            (Item@v2 { amount = current.amount, flag = b }, 1)
        }
    }
"#,
        )
        .unwrap();
        let rep_ambig = check_evolution(&v1, &v2_ambig);
        assert!(!rep_ambig.safe_to_release);
        let lens_ambig = rep_ambig.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            lens_ambig
                .details
                .iter()
                .any(|d| d.contains("Signature check FAILED") && d.contains("ambiguous")),
            "{:?}",
            lens_ambig.details
        );

        // Verify the exact same behavior via `verify_pure_migration_fns`.
        for (flag_expr, expect_ok) in [("prev_arch", false), ("retained_flag", true)] {
            let prog = parse(&format!(
                r#"
pub record V1 {{ amount Int where self >= 0 }}
pub record V2 {{ amount Int where self > 0  flag Int = 0 }}

pub pure fn up(old V1) (V2, Int) {{
    if old.amount == 0 {{
        (V2 {{ amount = 1, flag = 0 }}, 0)
    }} else {{
        (V2 {{ amount = old.amount, flag = 0 }}, 1)
    }}
}}

pub pure fn down(new V2, arch Int) V1 {{
    if arch == 0 && new.amount == 1 {{
        V1 {{ amount = 0 }}
    }} else {{
        V1 {{ amount = new.amount }}
    }}
}}

pub pure fn reup(current V1, prev_arch Int, retained_flag Int) (V2, Int) {{
    if current.amount == 0 {{
        (V2 {{ amount = 1, flag = {flag_expr} }}, 0)
    }} else {{
        (V2 {{ amount = current.amount, flag = {flag_expr} }}, 1)
    }}
}}
"#
            ))
            .unwrap();
            let res = verify_pure_migration_fns(
                &prog,
                "V1",
                "V2",
                "up",
                "down",
                Some("reup"),
                &["flag".into()],
                &[],
            )
            .unwrap();
            assert_eq!(res.reup_proved, Some(expect_ok), "flag_expr={flag_expr}: {res:?}");
        }
    }

    #[test]
    fn round3_1_named_args_rejected_fail_closed_to_match_jit_aot() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // Named argument reordering (`first(b = 0, a = 7)`) contradicts JIT & LLVM AOT
        // (which bind positionally and return 0), so verifier MUST fail closed!
        let v2_named = parse(
            r#"
import std.evolve
pub pure fn first(a Int, b Int) Int { a }

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {
        E@v2 { x = old.x, y = first(b = 0, a = 7) }
    }
@evolve.allow_loss(new.y)
pub pure fn down(new E@v2) E@v1 {
        E@v1 { x = new.x }
    }
"#,
        )
        .unwrap();
        let rep_named = check_evolution(&v1, &v2_named);
        assert!(
            !rep_named.safe_to_release,
            "named call arguments must fail closed: {:?}",
            rep_named
        );
        let lens_named = rep_named.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_named.totality_proved, "{:?}", lens_named);

        // Positive control: positional `first(7, 0)` returns 7 in verifier, JIT, and AOT!
        let v2_pos = parse(
            r#"
import std.evolve
pub pure fn first(a Int, b Int) Int { a }

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {
        E@v2 { x = old.x, y = first(7, 0) }
    }
@evolve.allow_loss(new.y)
pub pure fn down(new E@v2) E@v1 {
        E@v1 { x = new.x }
    }
"#,
        )
        .unwrap();
        let rep_pos = check_evolution(&v1, &v2_pos);
        assert!(
            rep_pos.safe_to_release,
            "positional helper call must pass: {:?}",
            rep_pos
        );
    }

    #[test]
    fn round3_2_narrow_int_helper_param_preserves_bit_width() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // `twice(100)` overflows Int8 (JIT/AOT return -56, not 200) -> MUST be rejected!
        let v2_overflow = parse(
            r#"
import std.evolve
pub pure fn twice(x Int8) Int {
    (x + x) as Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 200
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {
        E@v2 { x = old.x, y = twice(100) }
    }
@evolve.allow_loss(new.y)
pub pure fn down(new E@v2) E@v1 {
        E@v1 { x = new.x }
    }
"#,
        )
        .unwrap();
        let rep_ovf = check_evolution(&v1, &v2_overflow);
        assert!(
            !rep_ovf.safe_to_release,
            "Int8 overflow in twice(100) must be rejected: {:?}",
            rep_ovf
        );
        let lens_ovf = rep_ovf.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_ovf.totality_proved, "{:?}", lens_ovf);

        // Positive control: `twice(50)` fits in Int8 (`50 + 50 == 100`) -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub pure fn twice(x Int8) Int {
    (x + x) as Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 100
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {
        E@v2 { x = old.x, y = twice(50) }
    }
@evolve.allow_loss(new.y)
pub pure fn down(new E@v2) E@v1 {
        E@v1 { x = new.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "non-overflowing twice(50) must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round3_3_local_archive_cannot_shadow_top_level_record_internal_field_type() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) id Int
}
"#,
        )
        .unwrap();

        let make_v2 = |local_arch_name: &str| {
            parse(&format!(
                r#"
import std.evolve
pub record Payload {{
    v Int where self > 0
}}

pub record Envelope {{
    p Payload
}}

@evolve.schema("cfg.Item")
pub record Item {{
    @evolve.field(1) id Int
}}

@evolve.archive
pub record {local_arch_name} {{
    v Int
}}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) (Item@v2, Envelope) {{
        (Item@v2 {{ id = old.id }}, Envelope {{ p = Payload {{ v = 0 }} }})
    }}
pub pure fn down(new Item@v2, arch Envelope) Item@v1 {{
        Item@v1 {{ id = new.id }}
    }}
"#
            ))
            .unwrap()
        };

        // Both colliding `archive Payload` AND non-colliding `archive LocalSnap` MUST reject v = 0!
        for local_name in ["Payload", "LocalSnap"] {
            let rep = check_evolution(&v1, &make_v2(local_name));
            assert!(
                !rep.safe_to_release,
                "local archive `{local_name}` must not shadow top-level Payload inside Envelope: {:?}",
                rep
            );
            let lens = rep.entities[0].lens_verified.as_ref().unwrap();
            assert!(
                !lens.totality_proved,
                "Envelope {{ p = Payload {{ v = 0 }} }} must fail Law 1 (local archive={local_name}): {:?}",
                lens
            );
        }
    }

    #[test]
    fn round3_4_integer_widening_enforces_reup_v1_write_preservation() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("inv.Line")
pub record Line {
    @evolve.field(1) qty Int32
}
"#,
        )
        .unwrap();

        // Buggy `reup` overwrites V2-visible `qty` with 0 and hides `current.qty` in archive:
        // Law 3b MUST reject even when `qty` widens from `Int32` to `Int64`!
        let v2_buggy = parse(
            r#"
import std.evolve
@evolve.schema("inv.Line")
pub record Line {
    @evolve.field(1) qty  Int64
    @evolve.field(2) note Option[Text] = None
}

@evolve.archive
pub record SavedQty {
        orig Int32
    }
@evolve.migration(entity = "Line", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Line@v1) (Line@v2, SavedQty) {
        (Line@v2 { qty = old.qty as Int64, note = None }, SavedQty { orig = old.qty })
    }
@evolve.retain(new.note)
pub pure fn down(new Line@v2, arch SavedQty) Line@v1 {
        Line@v1 { qty = arch.orig }
    }
pub pure fn reup(current Line@v1, retained_note Option[Text], prev_arch SavedQty) (Line@v2, SavedQty) {
        (Line@v2 { qty = 0, note = retained_note }, SavedQty { orig = current.qty })
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "widening Int32 -> Int64 must not skip reup V1 write preservation: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(
            lens_buggy.reup_proved,
            Some(false),
            "clobbering qty with 0 in reup must fail Law 3b: {:?}",
            lens_buggy
        );

        // Positive control: preserving `qty = current.qty as Int64` with lossless V2->V1 downgrade MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("inv.Line")
pub record Line {
    @evolve.field(1) qty  Int64 where -2147483648 <= self && self <= 2147483647
    @evolve.field(2) note Option[Text] = None
}

@evolve.archive
pub record SavedQty {
        orig Int32
    }
@evolve.migration(entity = "Line", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Line@v1) (Line@v2, SavedQty) {
        (Line@v2 { qty = old.qty as Int64, note = None }, SavedQty { orig = old.qty })
    }
@evolve.retain(new.note)
pub pure fn down(new Line@v2, arch SavedQty) Line@v1 {
        Line@v1 { qty = new.qty as Int32 }
    }
pub pure fn reup(current Line@v1, retained_note Option[Text], prev_arch SavedQty) (Line@v2, SavedQty) {
        (Line@v2 { qty = current.qty as Int64, note = retained_note }, SavedQty { orig = current.qty })
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "preserving widened qty in reup must pass: {:?}",
            rep_ok
        );
        let lens_ok = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_ok.reup_proved, Some(true), "{:?}", lens_ok);
    }

    #[test]
    fn round3_5_distinct_enums_sharing_variant_name_rejected() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Mode { Present, Absent }

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) id Int
}
"#,
        )
        .unwrap();

        // Returning `Other.Present` where `Mode` is expected MUST be rejected!
        let v2_wrong_enum = parse(
            r#"
import std.evolve
pub enum Mode { Present, Absent }
pub enum Other { Present }

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) id   Int
    @evolve.field(2) mode Mode = Mode.Present
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) Item@v2 {
        Item@v2 { id = old.id, mode = Other.Present }
    }
@evolve.allow_loss(new.mode)
pub pure fn down(new Item@v2) Item@v1 {
        Item@v1 { id = new.id }
    }
"#,
        )
        .unwrap();
        let rep_wrong = check_evolution(&v1, &v2_wrong_enum);
        assert!(
            !rep_wrong.safe_to_release,
            "Other.Present must not satisfy Mode field: {:?}",
            rep_wrong
        );
        let lens_wrong = rep_wrong.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_wrong.totality_proved, "{:?}", lens_wrong);

        // Positive control: `Mode.Present` MUST pass!
        let v2_right_enum = parse(
            r#"
import std.evolve
pub enum Mode { Present, Absent }
pub enum Other { Present }

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) id   Int
    @evolve.field(2) mode Mode = Mode.Present
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) Item@v2 {
        Item@v2 { id = old.id, mode = Mode.Present }
    }
@evolve.allow_loss(new.mode)
pub pure fn down(new Item@v2) Item@v1 {
        Item@v1 { id = new.id }
    }
"#,
        )
        .unwrap();
        let rep_right = check_evolution(&v1, &v2_right_enum);
        assert!(
            rep_right.safe_to_release,
            "Mode.Present must pass: {:?}",
            rep_right
        );
    }

    #[test]
    fn round3_6_if_branch_merge_rejects_mismatched_record_types_in_either_order() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        for (cond, then_rec, else_rec) in [
            ("old.x >= 0", "E@v2 { x = old.x }", "Wrong { x = old.x }"),
            ("old.x < 0", "Wrong { x = old.x }", "E@v2 { x = old.x }"),
        ] {
            let v2 = parse(&format!(
                r#"
import std.evolve
pub record Wrong {{
    x Int
}}

@evolve.schema("cfg.E")
pub record E {{
    @evolve.field(1) x Int
}}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {{
        if {cond} {{ {then_rec} }} else {{ {else_rec} }}
    }}
pub pure fn down(new E@v2) E@v1 {{
        E@v1 {{ x = new.x }}
    }}
"#
            ))
            .unwrap();
            let rep = check_evolution(&v1, &v2);
            assert!(
                !rep.safe_to_release,
                "mixing E@v2 and Wrong across if branches must fail in both orders (cond={cond}): {:?}",
                rep
            );
            let lens = rep.entities[0].lens_verified.as_ref().unwrap();
            assert!(!lens.totality_proved, "{:?}", lens);
        }
    }

    #[test]
    fn round4_1_allow_loss_bound_to_version_and_stable_slot() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) note Int
}
"#,
        )
        .unwrap();

        // V2 renames slot 1 (`note` -> `memo`) and adds slot 2 named `note`.
        // Declaring ONLY `allow_loss(n.note)` (V2 slot 2) must NEVER exempt V1 slot 1 (`note`)!
        let v2_buggy = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) memo Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { memo = o.note, note = 0 }
    }
@evolve.allow_loss(n.note)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { note = 0 }
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "allow_loss(n.note) on V2 slot 2 must NOT exempt V1 slot 1: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_buggy.roundtrip_proved, "{:?}", lens_buggy);

        // Positive control 1: restoring V1 slot 1 from `n.memo` while dropping V2 slot 2 (`n.note`) MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) memo Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { memo = o.note, note = 0 }
    }
@evolve.allow_loss(n.note)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { note = n.memo }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "preserving slot 1 via n.memo while allow_loss(n.note) on slot 2 must pass: {:?}",
            rep_ok
        );

        // Positive control 2: explicitly allowing loss on BOTH slot 2 (`n.note`) and slot 1 (`n.memo`) passes!
        let v2_both_loss = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) memo Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { memo = o.note, note = 0 }
    }
@evolve.allow_loss(n.note)
@evolve.allow_loss(n.memo)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { note = 0 }
    }
"#,
        )
        .unwrap();
        let rep_both = check_evolution(&v1, &v2_both_loss);
        assert!(
            rep_both.safe_to_release,
            "explicitly allowing loss on both slots must pass: {:?}",
            rep_both
        );

        // Negative control: `allow_loss(o.note)` on `up` exempts V1 slot 1 ONLY, not V2 added slot 2!
        let v2_up_only = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) memo Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
@evolve.allow_loss(o.note)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { memo = 0, note = 0 }
    }
pub pure fn down(n E@v2) E@v1 {
        E@v1 { note = 0 }
    }
"#,
        )
        .unwrap();
        let rep_up_only = check_evolution(&v1, &v2_up_only);
        assert!(
            !rep_up_only.safe_to_release,
            "allow_loss(o.note) on V1 slot 1 must NOT satisfy Law 3a for V2 slot 2: {:?}",
            rep_up_only
        );
    }

    #[test]
    fn round4_2_reup_preserves_nested_record_writes_after_adding_field() {
        let v1 = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();

        // Buggy `reup`: writes visible `qty = 0` into V2 while stashing real `cur.line.qty` in
        // archive so `down(reup)` passes — V2 added `Line.note`, which previously skipped Law 3b step 3!
        let v2_buggy = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = Line { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = Line { qty = a.orig_qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = Line { qty = 0, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "reup dropping V1 write to nested line.qty must fail Law 3b even after adding Line.note: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_buggy.reup_proved, Some(false), "{:?}", lens_buggy);

        // Positive control: `reup` preserves `cur.line.qty` in V2's visible `line.qty` while
        // explicitly declaring `allow_loss(n.line.note)` for V2-only `Line.note` -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = Line { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = Line { qty = cur.line.qty, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "reup preserving nested cur.line.qty must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round4_3_record_lit_narrow_int_preserves_bit_width() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // `let r = R { x = 100 }; (r.x + r.x) as Int`: Int8 overflows (-56 in JIT/AOT, NOT 200)!
        let v2_overflow = parse(
            r#"
import std.evolve
pub record R {
    x Int8
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 200
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let r = R { x = 100 }
        E@v2 { x = o.x, y = (r.x + r.x) as Int }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ovf = check_evolution(&v1, &v2_overflow);
        assert!(
            !rep_ovf.safe_to_release,
            "Int8 overflow via RecordLit field read must be rejected: {:?}",
            rep_ovf
        );
        let lens_ovf = rep_ovf.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_ovf.totality_proved, "{:?}", lens_ovf);

        // Positive control: `R { x = 50 }` fits and `50 + 50 == 100` does NOT overflow Int8 -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record R {
    x Int8
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 100
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let r = R { x = 50 }
        E@v2 { x = o.x, y = (r.x + r.x) as Int }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "non-overflowing RecordLit Int8 arithmetic must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round4_4_signed_unsigned_comparison_fails_closed_matching_runtime() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // `(1 as UInt64) > -1` returns 0 in JIT & LLVM AOT (unsigned icmp ugt), MUST NOT prove 7!
        let v2_mixed = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let v = if (1 as UInt64) > -1 { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_mixed = check_evolution(&v1, &v2_mixed);
        assert!(
            !rep_mixed.safe_to_release,
            "mixed signed/unsigned comparison `(1 as UInt64) > -1` must fail closed: {:?}",
            rep_mixed
        );
        let lens_mixed = rep_mixed.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_mixed.totality_proved, "{:?}", lens_mixed);

        // Positive control: comparing UInt64 against non-negative literal `0` or another UInt64 MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let v = if (1 as UInt64) > 0 { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "unsigned comparison `(1 as UInt64) > 0` must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round4_5_source_eq_dispatches_user_impl_eq_never_bypasses() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // Custom `impl Eq for R` compares parity: `R { x = 1 } == R { x = 3 }` is TRUE in JIT/AOT!
        // Claiming the `else` branch (7) is taken MUST be rejected!
        let v2_wrong_branch = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

impl Eq for R {
    pub pure fn eq(self, other R) Bool {
        self.x % 2 == other.x % 2
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = R { x = 1 }
        let b = R { x = 3 }
        let v = if a == b { 0 } else { 7 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_wrong = check_evolution(&v1, &v2_wrong_branch);
        assert!(
            !rep_wrong.safe_to_release,
            "source `==` must dispatch to user `impl Eq for R`, not structural equality: {:?}",
            rep_wrong
        );
        let lens_wrong = rep_wrong.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_wrong.totality_proved, "{:?}", lens_wrong);

        // Positive control: matching JIT/AOT (`a == b` is true, `a != b` is false -> 7) MUST pass!
        let v2_right_branch = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

impl Eq for R {
    pub pure fn eq(self, other R) Bool {
        self.x % 2 == other.x % 2
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = R { x = 1 }
        let b = R { x = 3 }
        let v = if a == b && !(a != b) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_right = check_evolution(&v1, &v2_right_branch);
        assert!(
            rep_right.safe_to_release,
            "source `==`/`!=` matching custom `impl Eq for R` must pass: {:?}",
            rep_right
        );

        // Positive control 2: `@derive(Eq)` works both before and after `expand_derives`
        // when `impl Eq for Int` is in scope (matching `taut check` E0207)!
        let mut v2_derived = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool {
        self == other
    }
}

@derive(Eq)
pub record R {
    x Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = R { x = 1 }
        let b = R { x = 3 }
        let v = if a == b { 0 } else { 7 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        assert!(
            check_evolution(&v1, &v2_derived).safe_to_release,
            "unexpanded @derive(Eq) must pass"
        );
        expand_derives(&mut v2_derived);
        assert!(
            check_evolution(&v1, &v2_derived).safe_to_release,
            "expanded @derive(Eq) must pass"
        );

        // Negative control: `==` on a record WITHOUT `impl Eq` or `@derive(Eq)` must fail closed!
        let v2_no_eq = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = R { x = 1 }
        let b = R { x = 1 }
        let v = if a == b { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_no_eq = check_evolution(&v1, &v2_no_eq);
        assert!(
            !rep_no_eq.safe_to_release,
            "comparing record without `Eq` impl must fail closed: {:?}",
            rep_no_eq
        );
    }

    #[test]
    fn round4_6_record_lit_version_tag_enforced() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // Case 1: V2 adds `note`; `up` returns `E@v1 { ... }` and `down` returns `E@v2 { ... }` -> MUST fail!
        let v2_swapped_added = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v1 { x = o.x, note = 0 }
    }
@evolve.allow_loss(n.note)
pub pure fn down(n E@v2) E@v1 {
        E@v2 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_swapped = check_evolution(&v1, &v2_swapped_added);
        assert!(
            !rep_swapped.safe_to_release,
            "contradictory @v1/@v2 tags on RecordLit must fail: {:?}",
            rep_swapped
        );
        let lens_swapped = rep_swapped.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_swapped.totality_proved, "{:?}", lens_swapped);

        // Case 2: Same fields in V1 & V2, only `down` uses wrong `@v2` tag -> Law 2 MUST fail!
        let v2_wrong_down_tag = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { x = o.x }
    }
pub pure fn down(n E@v2) E@v1 {
        E@v2 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_down_tag = check_evolution(&v1, &v2_wrong_down_tag);
        assert!(
            !rep_down_tag.safe_to_release,
            "down returning E@v2 when E@v1 is expected must fail: {:?}",
            rep_down_tag
        );
        let lens_down_tag = rep_down_tag.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_down_tag.roundtrip_proved, "{:?}", lens_down_tag);

        // Positive control: matching `@v2` in `up` and `@v1` in `down` MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { x = o.x, note = 0 }
    }
@evolve.allow_loss(n.note)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "consistent @v2/@v1 RecordLit tags must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round5_1_v2_helper_record_lit_resolves_v2_defaults_never_v1() {
        let v1 = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
}
"#,
        )
        .unwrap();

        // V2 changes R to `{ x Int8, pad Int = 0 }`. Omitting defaulted `pad` in `R { x = 100 }`
        // MUST resolve to V2's R (Int8), NOT fall back to V1's R (Int64)!
        // JIT & LLVM AOT return -56, so claiming `y == 200` MUST fail!
        let v2_overflow = parse(
            r#"
import std.evolve
pub record R {
    x Int8
    pad Int = 0
}

pub pure fn calc() Int {
    let r = R { x = 100 }
    (r.x + r.x) as Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) y Int where self == 200
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { a = o.a, y = calc() }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { a = n.a }
    }
"#,
        )
        .unwrap();
        let rep_ovf = check_evolution(&v1, &v2_overflow);
        assert!(
            !rep_ovf.safe_to_release,
            "V2 helper RecordLit with omitted defaulted field must resolve to V2 R (Int8), not V1 R: {:?}",
            rep_ovf
        );
        let lens_ovf = rep_ovf.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_ovf.totality_proved, "{:?}", lens_ovf);

        // Positive control: explicitly specifying `pad = 0` in `R { x = 50, pad = 0 }` fits in Int8 (`100`) -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record R {
    x Int8
    pad Int = 0
}

pub pure fn calc() Int {
    let r = R { x = 50, pad = 0 }
    (r.x + r.x) as Int + r.pad
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) y Int where self == 100
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { a = o.a, y = calc() }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { a = n.a }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "V2 helper RecordLit with explicit pad = 0 (non-overflowing) must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round5_2_scalar_explicit_eq_method_dispatches_user_impl_eq() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // User defines parity `impl Eq for Int`: `1.eq(3)` returns `true` (7) in JIT & LLVM AOT!
        // Claiming `y == 0` MUST be rejected!
        let v2_wrong = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool {
        self % 2 == other % 2
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 0
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = 1
        let v = if a.eq(3) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_wrong = check_evolution(&v1, &v2_wrong);
        assert!(
            !rep_wrong.safe_to_release,
            "explicit Int::eq call must dispatch to user `impl Eq for Int`: {:?}",
            rep_wrong
        );
        let lens_wrong = rep_wrong.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_wrong.totality_proved, "{:?}", lens_wrong);

        // Positive control: `a.eq(3)` is true (7), while primitive `a == 3` is false -> MUST pass!
        let v2_right = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool {
        self % 2 == other % 2
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = 1
        let v = if a.eq(3) && !(a == 3) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_right = check_evolution(&v1, &v2_right);
        assert!(
            rep_right.safe_to_release,
            "explicit Int::eq returning 7 matching JIT/AOT must pass: {:?}",
            rep_right
        );
    }

    #[test]
    fn round5_3_tuple_and_enum_source_eq_without_impl_eq_fail_closed() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // 1. Tuple `a == b`: JIT & LLVM AOT compare heap pointers (`false`), MUST fail closed!
        let v2_tuple_eq = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = (1, 2)
        let b = (1, 2)
        let v = if a == b { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_tup = check_evolution(&v1, &v2_tuple_eq);
        assert!(
            !rep_tup.safe_to_release,
            "tuple `==` must fail closed (runtime compares heap pointers): {:?}",
            rep_tup
        );

        // 2. Enum `a == b` without `impl Eq`: JIT returns `false`, AOT returns `true`, MUST fail closed!
        let v2_enum_eq = parse(
            r#"
import std.evolve
pub enum Mode {
    A
    B
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = Mode.A
        let b = Mode.A
        let v = if a == b { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_en = check_evolution(&v1, &v2_enum_eq);
        assert!(
            !rep_en.safe_to_release,
            "enum `==` without explicit `impl Eq` must fail closed: {:?}",
            rep_en
        );

        // 3. Positive control: element-wise tuple comparison & `match` on enum (or explicit `impl Eq`) pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub enum Mode {
    A
    B
}

impl Eq for Mode {
    pub pure fn eq(self, other Mode) Bool {
        match self {
            Mode.A => match other { Mode.A => true _ => false }
            Mode.B => match other { Mode.B => true _ => false }
        }
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = (1, 2)
        let b = (1, 2)
        let m1 = Mode.A
        let m2 = Mode.A
        let v = if a.0 == b.0 && a.1 == b.1 && m1 == m2 { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "explicit elementwise tuple compare + explicit impl Eq for enum must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round5_4_nested_added_v2_field_requires_retain_or_allow_loss() {
        let v1 = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();

        // Negative reproducer: V2 adds `line.note Option[Int]`, `down` copies only `qty`,
        // `reup` hardcodes `note = None` with NO `retain`/`allow_loss` -> MUST fail Law 3a!
        let v2_silent_drop = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Option[Int]
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, note = None } }
    }
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = cur.line.qty, note = None } }
    }
"#,
        )
        .unwrap();
        let rep_drop = check_evolution(&v1, &v2_silent_drop);
        assert!(
            !rep_drop.safe_to_release,
            "silently dropping V2-added nested field line.note without retain/allow_loss must fail: {:?}",
            rep_drop
        );
        let lens_drop = rep_drop.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_drop.roundtrip_proved, "{:?}", lens_drop);

        // Negative control 2: `retain(n.line.note)` declared, but `reup` ignores retained_note and writes `None` -> MUST fail Law 3b!
        let v2_bad_reup = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Option[Int]
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, note = None } }
    }
@evolve.retain(n.line.note)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, retained_note Option[Int]) Order@v2 {
        Order@v2 { line = Line { qty = cur.line.qty, note = None } }
    }
"#,
        )
        .unwrap();
        let rep_bad_reup = check_evolution(&v1, &v2_bad_reup);
        assert!(
            !rep_bad_reup.safe_to_release,
            "reup dropping retained nested field line.note must fail Law 3b: {:?}",
            rep_bad_reup
        );
        let lens_bad = rep_bad_reup.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_bad.reup_proved, Some(false), "{:?}", lens_bad);

        // Positive control: `retain(n.line.note)` + `reup` preserving BOTH `cur.line.qty` AND `retained_note` -> MUST pass!
        let v2_good_retain = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Option[Int]
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, note = None } }
    }
@evolve.retain(n.line.note)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, retained_note Option[Int]) Order@v2 {
        Order@v2 { line = Line { qty = cur.line.qty, note = retained_note } }
    }
"#,
        )
        .unwrap();
        let rep_good = check_evolution(&v1, &v2_good_retain);
        assert!(
            rep_good.safe_to_release,
            "retaining nested line.note and preserving cur.line.qty must pass: {:?}",
            rep_good
        );
    }

    #[test]
    fn round5_5_expanded_tuple_enforces_reup_v1_write_preservation() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) pair (Int, Int)
}
"#,
        )
        .unwrap();

        // Negative reproducer: shared field expands `(Int, Int)` -> `(Int, Int, Bool)`.
        // `reup` overwrites slot 0 with `0` while stashing real `cur.pair.0` in archive -> MUST fail Law 3b!
        let v2_buggy = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) pair (Int, Int, Bool)
}

@evolve.archive
pub record Saved {
        orig0 Int
    }
@evolve.migration(entity = "E", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o E@v1) (E@v2, Saved) {
        (E@v2 { pair = (o.pair.0, o.pair.1, false) }, Saved { orig0 = o.pair.0 })
    }
@evolve.allow_loss(n.pair.2)
pub pure fn down(n E@v2, a Saved) E@v1 {
        E@v1 { pair = (a.orig0, n.pair.1) }
    }
pub pure fn reup(cur E@v1, prev Saved) (E@v2, Saved) {
        (E@v2 { pair = (0, cur.pair.1, false) }, Saved { orig0 = cur.pair.0 })
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "reup overwriting original tuple position 0 after appending Bool must fail Law 3b: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_buggy.reup_proved, Some(false), "{:?}", lens_buggy);

        // Positive control: `reup` preserves `cur.pair.0` and `cur.pair.1` (and retains `pair.2`) -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) pair (Int, Int, Bool)
}

@evolve.archive
pub record Saved {
        orig0 Int
    }
@evolve.migration(entity = "E", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o E@v1) (E@v2, Saved) {
        (E@v2 { pair = (o.pair.0, o.pair.1, false) }, Saved { orig0 = o.pair.0 })
    }
@evolve.retain(n.pair.2)
pub pure fn down(n E@v2, a Saved) E@v1 {
        E@v1 { pair = (n.pair.0, n.pair.1) }
    }
pub pure fn reup(cur E@v1, retained_pair_2 Bool, prev Saved) (E@v2, Saved) {
        (E@v2 { pair = (cur.pair.0, cur.pair.1, retained_pair_2) }, Saved { orig0 = cur.pair.0 })
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "reup preserving expanded tuple positions 0, 1 and retaining position 2 must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round6_1_omitted_nonzero_default_field_fails_closed() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
}
"#,
        )
        .unwrap();

        // Negative reproducer: `R { x = 3 }.step` omits `step Int = 7`.
        // JIT & LLVM AOT zero-initialize omitted fields (return 0), NOT 7 -> MUST fail closed!
        let v2_omitted = parse(
            r#"
import std.evolve
pub record R {
    x Int
    step Int = 7
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let r = R { x = 3 }
        E@v2 { a = o.a, y = r.step }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { a = n.a }
    }
"#,
        )
        .unwrap();
        let rep_omit = check_evolution(&v1, &v2_omitted);
        assert!(
            !rep_omit.safe_to_release,
            "omitted defaulted field `step Int = 7` must fail closed: {:?}",
            rep_omit
        );
        let lens_omit = rep_omit.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_omit.totality_proved, "{:?}", lens_omit);

        // Positive control: explicitly writing `step = 7` matches JIT, LLVM AOT, and verifier!
        let v2_explicit = parse(
            r#"
import std.evolve
pub record R {
    x Int
    step Int = 7
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let r = R { x = 3, step = 7 }
        E@v2 { a = o.a, y = r.step }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { a = n.a }
    }
"#,
        )
        .unwrap();
        let rep_exp = check_evolution(&v1, &v2_explicit);
        assert!(
            rep_exp.safe_to_release,
            "explicitly initialized `R {{ x = 3, step = 7 }}` must pass: {:?}",
            rep_exp
        );
    }

    #[test]
    fn round6_2_scalar_eq_distinguishes_int_vs_int64_and_rejects_missing_method() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // 1. Both `Int.eq` (false) and `Int64.eq` (true) defined:
        //    `let a Int64 = 1; a.eq(a)` MUST pick `Int64.eq` (true), NOT `Int.eq` (false)!
        let v2_wrong_branch = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool { false }
}

impl Eq for Int64 {
    pub pure fn eq(self, other Int64) Bool { true }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 0
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a Int64 = 1
        let v = if a.eq(a) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_wrong = check_evolution(&v1, &v2_wrong_branch);
        assert!(
            !rep_wrong.safe_to_release,
            "let a Int64 = 1; a.eq(a) must dispatch to Int64.eq (true -> 7), not Int.eq (0): {:?}",
            rep_wrong
        );

        // Positive control: `a.eq(a)` (Int64) -> true, `b.eq(b)` (Int) -> false!
        let v2_right_branch = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool { false }
}

impl Eq for Int64 {
    pub pure fn eq(self, other Int64) Bool { true }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a Int64 = 1
        let b Int = 1
        let v = if a.eq(a) && !b.eq(b) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_right = check_evolution(&v1, &v2_right_branch);
        assert!(
            rep_right.safe_to_release,
            "Int64.eq and Int.eq exact dispatch must pass: {:?}",
            rep_right
        );

        // 2. No `eq` method defined on `Int` at all -> MUST fail closed (matching E0207)!
        let v2_no_eq = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = 1
        let v = if a.eq(a) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_no_eq = check_evolution(&v1, &v2_no_eq);
        assert!(
            !rep_no_eq.safe_to_release,
            "calling .eq() on scalar with no impl Eq must fail closed (matching E0207): {:?}",
            rep_no_eq
        );
    }

    #[test]
    fn round6_3_added_v2_enum_variant_requires_explicit_allow_loss() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Mode {
    On
    Off
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) mode Mode
}
"#,
        )
        .unwrap();

        // Negative reproducer: V2 adds `Config(Int)`; `down`/`reup` collapse it to `On` with NO policy!
        let v2_silent = parse(
            r#"
import std.evolve
pub enum Mode {
    On
    Off
    Config { val Int }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o E@v1) E@v2 {
        let m = match o.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
pub pure fn down(n E@v2) E@v1 {
        let m = match n.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
            Mode.Config(_) => Mode.On
        }
        E@v1 { mode = m }
    }
pub pure fn reup(cur E@v1) E@v2 {
        let m = match cur.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
"#,
        )
        .unwrap();
        let rep_silent = check_evolution(&v1, &v2_silent);
        assert!(
            !rep_silent.safe_to_release,
            "silently dropping V2-added enum variant Mode.Config without allow_loss must fail: {:?}",
            rep_silent
        );
        let lens_silent = rep_silent.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_silent.roundtrip_proved, "{:?}", lens_silent);

        // Positive control: `allow_loss(n.mode.Config)` allows dropping ONLY `Config` while protecting `On`/`Off`!
        let v2_allowed = parse(
            r#"
import std.evolve
pub enum Mode {
    On
    Off
    Config { val Int }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o E@v1) E@v2 {
        let m = match o.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
@evolve.allow_loss(n.mode.Config)
pub pure fn down(n E@v2) E@v1 {
        let m = match n.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
            Mode.Config(_) => Mode.On
        }
        E@v1 { mode = m }
    }
pub pure fn reup(cur E@v1) E@v2 {
        let m = match cur.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
"#,
        )
        .unwrap();
        let rep_allowed = check_evolution(&v1, &v2_allowed);
        assert!(
            rep_allowed.safe_to_release,
            "allow_loss(n.mode.Config) must allow dropping Config while keeping On/Off protected: {:?}",
            rep_allowed
        );

        // Sibling protection check: with `allow_loss(n.mode.Config)`, corrupting `Off -> On` MUST still fail!
        let v2_corrupt_off = parse(
            r#"
import std.evolve
pub enum Mode {
    On
    Off
    Config { val Int }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let m = match o.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
@evolve.allow_loss(n.mode.Config)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { mode = Mode.On }
    }
"#,
        )
        .unwrap();
        let rep_corrupt = check_evolution(&v1, &v2_corrupt_off);
        assert!(
            !rep_corrupt.safe_to_release,
            "allow_loss(n.mode.Config) must NOT exempt existing variant Mode.Off: {:?}",
            rep_corrupt
        );
    }

    #[test]
    fn round6_4_renamed_nested_record_enforces_reup_write_preservation() {
        let v1 = parse(
            r#"
import std.evolve
pub record LineV1 {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV1
}
"#,
        )
        .unwrap();

        // Negative reproducer: nested record renamed `LineV1` -> `LineV2`, both have `@evolve.field(1) qty`.
        // `reup` overwrites visible `qty` with 0 while stashing real qty in archive -> MUST fail Law 3b!
        let v2_buggy = parse(
            r#"
import std.evolve
pub record LineV2 {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV2
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = LineV1 { qty = a.orig_qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = 0, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "renamed nested record LineV1->LineV2 must still enforce reup write preservation on slot 1 (qty): {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_buggy.reup_proved, Some(false), "{:?}", lens_buggy);

        // Positive control: `reup` preserves `cur.line.qty` -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record LineV2 {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV2
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = LineV1 { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = cur.line.qty, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "renamed nested record LineV1->LineV2 preserving cur.line.qty must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round6_5_option_nested_path_allow_loss_works_and_protects_siblings() {
        let v1 = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Option[Line]
}
"#,
        )
        .unwrap();

        // 1. Without policy -> Law 3a rejects and suggests `allow_loss(line.Some.note)`.
        let v2_no_pol = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Option[Line]
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        let l = match o.line {
            Some(x) => Some(Line { qty = x.qty, note = 0 })
            None => None
        }
        Order@v2 { line = l }
    }
pub pure fn down(n Order@v2) Order@v1 {
        let l = match n.line {
            Some(x) => Some(Line { qty = x.qty })
            None => None
        }
        Order@v1 { line = l }
    }
"#,
        )
        .unwrap();
        let rep_no_pol = check_evolution(&v1, &v2_no_pol);
        assert!(!rep_no_pol.safe_to_release, "{:?}", rep_no_pol);
        let lens_no_pol = rep_no_pol.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            lens_no_pol
                .details
                .iter()
                .any(|d| d.contains("allow_loss(line.Some.note)")),
            "diagnostic should suggest actionable `allow_loss(line.Some.note)`: {:?}",
            lens_no_pol.details
        );

        // 2. Writing the EXACT suggested `allow_loss(n.line.Some.note)` MUST pass!
        let v2_exact_pol = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Option[Line]
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        let l = match o.line {
            Some(x) => Some(Line { qty = x.qty, note = 0 })
            None => None
        }
        Order@v2 { line = l }
    }
@evolve.allow_loss(n.line.Some.note)
pub pure fn down(n Order@v2) Order@v1 {
        let l = match n.line {
            Some(x) => Some(Line { qty = x.qty })
            None => None
        }
        Order@v1 { line = l }
    }
"#,
        )
        .unwrap();
        let rep_exact = check_evolution(&v1, &v2_exact_pol);
        assert!(
            rep_exact.safe_to_release,
            "allow_loss(n.line.Some.note) must be accepted: {:?}",
            rep_exact
        );

        // 3. Sibling protection: with `allow_loss(n.line.Some.note)`, zeroing `qty` MUST still fail!
        let v2_drops_qty = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Option[Line]
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        let l = match o.line {
            Some(x) => Some(Line { qty = x.qty, note = 0 })
            None => None
        }
        Order@v2 { line = l }
    }
@evolve.allow_loss(n.line.Some.note)
pub pure fn down(n Order@v2) Order@v1 {
        let l = match n.line {
            Some(x) => Some(Line { qty = 0 })
            None => None
        }
        Order@v1 { line = l }
    }
"#,
        )
        .unwrap();
        let rep_drops = check_evolution(&v1, &v2_drops_qty);
        assert!(
            !rep_drops.safe_to_release,
            "allow_loss(n.line.Some.note) must keep sibling line.Some.qty protected: {:?}",
            rep_drops
        );
    }

    #[test]
    fn round6_6_nested_existing_field_allow_loss_honored_in_law2_and_protects_siblings() {
        let v1 = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) token Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();

        // Positive: `allow_loss(n.line.token)` exempts ONLY `token` in Law 2 while preserving `qty` -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) token Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, token = o.line.token } }
    }
@evolve.allow_loss(n.line.token)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty, token = 0 } }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "allow_loss(n.line.token) must allow zeroing token in Law 2 while keeping qty: {:?}",
            rep_ok
        );

        // Negative: with `allow_loss(n.line.token)`, zeroing sibling `qty` too MUST fail Law 2!
        let v2_drops_qty = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) token Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, token = o.line.token } }
    }
@evolve.allow_loss(n.line.token)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = 0, token = 0 } }
    }
"#,
        )
        .unwrap();
        let rep_drops = check_evolution(&v1, &v2_drops_qty);
        assert!(
            !rep_drops.safe_to_release,
            "allow_loss(n.line.token) must NOT exempt sibling field line.qty in Law 2: {:?}",
            rep_drops
        );
        let lens_drops = rep_drops.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_drops.roundtrip_proved, "{:?}", lens_drops);
    }

    #[test]
    fn round7_1_lhs_int_literal_arithmetic_preserves_rhs_int64_eq_dispatch() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("calc.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expr: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
impl Eq for Int {{
    pure fn eq(self, other Int) Bool {{ false }}
}}

impl Eq for Int64 {{
    pure fn eq(self, other Int64) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a Int64 = 3
    let b = {expr}
    if b.eq(b) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("calc.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `1 + a` (with `a: Int64`) has runtime type `Int64`, so `b.eq(b)` calls `Int64.eq` -> `7`!
        let rep_wrong = check_evolution(&v1, &make_v2("1 + a", 0));
        assert!(
            !rep_wrong.safe_to_release,
            "1 + (a: Int64) must NOT prove flag == 0 (runtime calls Int64.eq -> 7): {:?}",
            rep_wrong
        );
        let rep_right = check_evolution(&v1, &make_v2("1 + a", 7));
        assert!(
            rep_right.safe_to_release,
            "1 + (a: Int64) must prove flag == 7 matching JIT & LLVM AOT: {:?}",
            rep_right
        );

        // Control: `a + 1` also has runtime type `Int64` -> `7` (rejects `0`).
        assert!(check_evolution(&v1, &make_v2("a + 1", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("a + 1", 0)).safe_to_release);
    }

    #[test]
    fn round7_2_record_and_enum_alias_eq_dispatch_matches_runtime() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("alias.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |ann: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{
    x Int
}}

pub type RR = R

impl Eq for R {{
    pure fn eq(self, other R) Bool {{ false }}
}}

impl Eq for RR {{
    pure fn eq(self, other RR) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a {ann} = R {{ x = 3 }}
    if a.eq(a) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("alias.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `let a RR = R { x = 3 }; a.eq(a)` dispatches to `RR.eq` -> `7` (rejects `0`)!
        let rep_rr_wrong = check_evolution(&v1, &make_v2("RR", 0));
        assert!(
            !rep_rr_wrong.safe_to_release,
            "alias RR receiver must NOT dispatch to R.eq (0): {:?}",
            rep_rr_wrong
        );
        let rep_rr_right = check_evolution(&v1, &make_v2("RR", 7));
        assert!(
            rep_rr_right.safe_to_release,
            "alias RR receiver must dispatch to RR.eq (7): {:?}",
            rep_rr_right
        );

        // Control: `let a R = R { x = 3 }; a.eq(a)` dispatches to `R.eq` -> `0` (rejects `7`)!
        assert!(check_evolution(&v1, &make_v2("R", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("R", 7)).safe_to_release);
    }

    #[test]
    fn round7_3_scalar_to_record_slot_upgrade_blocks_silent_v2_loss_and_allows_lossless_or_policy()
    {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Int
}
"#,
        )
        .unwrap();

        // Negative 1: scalar `line: Int` -> record `line: Line { value Int, note Text }` with
        // `reup` resetting `note = ""` and NO `retain` or `allow_loss` -> MUST FAIL!
        let v2_lossy_reup = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { value = o.line, note = "" } }
    }
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1) Order@v2 {
        Order@v2 { line = Line { value = cur.line, note = "" } }
    }
"#,
        )
        .unwrap();
        let rep_lossy_reup = check_evolution(&v1, &v2_lossy_reup);
        assert!(
            !rep_lossy_reup.safe_to_release,
            "scalar->record slot upgrade silently dropping Line.note in reup must fail: {:?}",
            rep_lossy_reup
        );
        let lens_lossy_reup = rep_lossy_reup.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_lossy_reup.reup_proved, Some(false), "{:?}", lens_lossy_reup);

        // Negative 2: SAME without `reup` (`up` + `down` only) -> MUST ALSO FAIL!
        let v2_lossy_no_reup = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { value = o.line, note = "" } }
    }
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
"#,
        )
        .unwrap();
        let rep_lossy_no_reup = check_evolution(&v1, &v2_lossy_no_reup);
        assert!(
            !rep_lossy_no_reup.safe_to_release,
            "scalar->record slot upgrade silently dropping Line.note without reup must fail: {:?}",
            rep_lossy_no_reup
        );

        // Negative 3: SAME with a non-Option `archive Dummy { tag Int }` -> MUST ALSO FAIL!
        let v2_lossy_non_opt_arch = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.archive
pub record Dummy {
        tag Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Dummy) {
        (Order@v2 { line = Line { value = o.line, note = "" } }, Dummy { tag = 0 })
    }
pub pure fn down(n Order@v2, a Dummy) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1, prev Dummy) (Order@v2, Dummy) {
        (Order@v2 { line = Line { value = cur.line, note = "" } }, prev)
    }
"#,
        )
        .unwrap();
        let rep_lossy_arch = check_evolution(&v1, &v2_lossy_non_opt_arch);
        assert!(
            !rep_lossy_arch.safe_to_release,
            "scalar->record slot upgrade with non-Option archive silently dropping Line.note must fail: {:?}",
            rep_lossy_arch
        );

        // Positive 1: explicit `retain(n.line.note)` + `reup` restoring `note` -> MUST PASS!
        let v2_retained = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { value = o.line, note = "" } }
    }
@evolve.retain(n.line.note)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1, retained_line_note Text) Order@v2 {
        Order@v2 { line = Line { value = cur.line, note = retained_line_note } }
    }
"#,
        )
        .unwrap();
        let rep_retained = check_evolution(&v1, &v2_retained);
        assert!(
            rep_retained.safe_to_release,
            "scalar->record with retain(n.line.note) restored by reup must pass: {:?}",
            rep_retained
        );

        // Positive 2: explicit `allow_loss(n.line.note)` -> MUST PASS (and still protect `value`)!
        let v2_allow_loss = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { value = o.line, note = "" } }
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1) Order@v2 {
        Order@v2 { line = Line { value = cur.line, note = "" } }
    }
"#,
        )
        .unwrap();
        let rep_allow_loss = check_evolution(&v1, &v2_allow_loss);
        assert!(
            rep_allow_loss.safe_to_release,
            "scalar->record with allow_loss(n.line.note) must pass: {:?}",
            rep_allow_loss
        );

        // Positive 3: genuinely lossless single-field wrapper `Wrap { value Int }` -> MUST PASS
        // without requiring artificial `retain` or `allow_loss`!
        let v2_lossless_wrap = parse(
            r#"
import std.evolve
pub record Wrap {
    @evolve.field(1) value Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Wrap
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Wrap { value = o.line } }
    }
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1) Order@v2 {
        Order@v2 { line = Wrap { value = cur.line } }
    }
"#,
        )
        .unwrap();
        let rep_wrap = check_evolution(&v1, &v2_lossless_wrap);
        assert!(
            rep_wrap.safe_to_release,
            "lossless scalar->Wrap{{value}} upgrade must pass: {:?}",
            rep_wrap
        );
    }

    #[test]
    fn round7_4_duplicate_nested_field_slot_rejected_with_and_without_lens() {
        let v1 = parse(
            r#"
import std.evolve
pub record LineV1 {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV1
}
"#,
        )
        .unwrap();

        // Negative 1 (with lens): duplicate `@evolve.field(1)` on nested `LineV2` MUST fail schema check
        // before Z3 even when no policy mentions `LineV2`!
        let v2_dup_lens = parse(
            r#"
import std.evolve
pub record LineV2 {
    @evolve.field(1) qty Int
    @evolve.field(1) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV2
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = o.line.qty, note = o.line.qty } }, Saved { orig_qty = o.line.qty })
    }
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = LineV1 { qty = a.orig_qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = 0, note = cur.line.qty } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_dup_lens = check_evolution(&v1, &v2_dup_lens);
        assert!(
            !rep_dup_lens.safe_to_release,
            "duplicate @evolve.field(1) on nested LineV2 must be rejected: {:?}",
            rep_dup_lens
        );

        // Negative 2 (without lens): duplicate `@evolve.field(1)` on nested `Line` MUST fail HotfixCompatible!
        let v1_same = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();
        let v2_dup_nolens = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(1) note Int = 0
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();
        let rep_dup_nolens = check_evolution(&v1_same, &v2_dup_nolens);
        assert!(
            !rep_dup_nolens.safe_to_release,
            "duplicate @evolve.field(1) on nested record without lens must NOT be HotfixCompatible: {:?}",
            rep_dup_nolens
        );

        // Positive control: distinct `@evolve.field(2) note` + preserving `cur.line.qty` + `allow_loss(n.line.note)` passes!
        let v2_ok = parse(
            r#"
import std.evolve
pub record LineV2 {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV2
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = LineV1 { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = cur.line.qty, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok).safe_to_release);
    }

    #[test]
    fn round7_5_variant_allow_loss_consistent_between_law2_and_law3b_for_option_and_result() {
        // 1. Option[Int] with `allow_loss(n.x.Some)`: both `down` and `reup` collapsing `Some` -> `None`
        //    must pass BOTH Law 2 AND Law 3b!
        let v1_opt = parse(
            r#"
import std.evolve
@evolve.schema("opt.Box")
pub record Box {
    @evolve.field(1) x Option[Int]
}
"#,
        )
        .unwrap();
        let v2_opt_ok = parse(
            r#"
import std.evolve
@evolve.schema("opt.Box")
pub record Box {
    @evolve.field(1) x Option[Int]
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { x = o.x }
    }
@evolve.allow_loss(n.x.Some)
pub pure fn down(n Box@v2) Box@v1 {
        Box@v1 { x = None }
    }
pub pure fn reup(cur Box@v1) Box@v2 {
        Box@v2 { x = None }
    }
"#,
        )
        .unwrap();
        let rep_opt_ok = check_evolution(&v1_opt, &v2_opt_ok);
        assert!(
            rep_opt_ok.safe_to_release,
            "allow_loss(n.x.Some) must allow reup to collapse Some->None just like Law 2: {:?}",
            rep_opt_ok
        );
        let lens_opt_ok = rep_opt_ok.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_opt_ok.roundtrip_proved && lens_opt_ok.reup_proved == Some(true));

        // Sibling protection: with `allow_loss(n.x.Some)`, turning `None` into `Some(0)` in `reup` MUST fail!
        let v2_opt_bad_none = parse(
            r#"
import std.evolve
@evolve.schema("opt.Box")
pub record Box {
    @evolve.field(1) x Option[Int]
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { x = o.x }
    }
@evolve.allow_loss(n.x.Some)
pub pure fn down(n Box@v2) Box@v1 {
        Box@v1 { x = None }
    }
pub pure fn reup(cur Box@v1) Box@v2 {
        Box@v2 { x = Some(0) }
    }
"#,
        )
        .unwrap();
        let rep_opt_bad = check_evolution(&v1_opt, &v2_opt_bad_none);
        assert!(
            !rep_opt_bad.safe_to_release,
            "allow_loss(n.x.Some) must still protect None -> Some corruption in reup: {:?}",
            rep_opt_bad
        );

        // 2. Result[Int, Int] with `allow_loss(n.x.Err)`: both `down` and `reup` collapsing `Err` -> `Ok(0)`
        //    while preserving `Ok(v)` must pass BOTH Law 2 AND Law 3b!
        let v1_res = parse(
            r#"
import std.evolve
@evolve.schema("res.Box")
pub record Box {
    @evolve.field(1) x Result[Int, Int]
}
"#,
        )
        .unwrap();
        let v2_res_ok = parse(
            r#"
import std.evolve
@evolve.schema("res.Box")
pub record Box {
    @evolve.field(1) x Result[Int, Int]
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { x = o.x }
    }
@evolve.allow_loss(n.x.Err)
pub pure fn down(n Box@v2) Box@v1 {
        let mapped = match n.x {
            Ok(v) => Ok(v)
            Err(_) => Ok(0)
        }
        Box@v1 { x = mapped }
    }
pub pure fn reup(cur Box@v1) Box@v2 {
        let mapped = match cur.x {
            Ok(v) => Ok(v)
            Err(_) => Ok(0)
        }
        Box@v2 { x = mapped }
    }
"#,
        )
        .unwrap();
        let rep_res_ok = check_evolution(&v1_res, &v2_res_ok);
        assert!(
            rep_res_ok.safe_to_release,
            "allow_loss(n.x.Err) must allow reup to collapse Err->Ok(0) while preserving Ok: {:?}",
            rep_res_ok
        );

        // Sibling protection: corrupting `Ok(v)` to `Ok(0)` in `reup` MUST still fail!
        let v2_res_bad_ok = parse(
            r#"
import std.evolve
@evolve.schema("res.Box")
pub record Box {
    @evolve.field(1) x Result[Int, Int]
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { x = o.x }
    }
@evolve.allow_loss(n.x.Err)
pub pure fn down(n Box@v2) Box@v1 {
        let mapped = match n.x {
            Ok(v) => Ok(v)
            Err(_) => Ok(0)
        }
        Box@v1 { x = mapped }
    }
pub pure fn reup(cur Box@v1) Box@v2 {
        Box@v2 { x = Ok(0) }
    }
"#,
        )
        .unwrap();
        let rep_res_bad = check_evolution(&v1_res, &v2_res_bad_ok);
        assert!(
            !rep_res_bad.safe_to_release,
            "allow_loss(n.x.Err) must still protect Ok(v) in reup: {:?}",
            rep_res_bad
        );
    }

    #[test]
    fn round8_1_optional_archive_checks_reachable_some_and_catches_missing_order_guard() {
        let v1_src = include_str!("../../../examples/evolution/order_v1.taut");
        let v2_src = include_str!("../../../examples/evolution/order_v2.taut");
        let v1 = parse(v1_src).unwrap();
        let v2_guarded = parse(v2_src).unwrap();

        // Original repo example with `Some(a) if new.amount == 1` MUST pass!
        let rep_ok = check_evolution(&v1, &v2_guarded);
        assert!(
            rep_ok.safe_to_release,
            "original examples/evolution/order_v2.taut with `if new.amount == 1` guard must pass: {:?}",
            rep_ok
        );

        // Removing the `if new.amount == 1` guard loses V2 writes (e.g. amount=9) on rows
        // carrying `Some(LegacyZero { original_amount = 0 })` -> MUST fail!
        let v2_unguarded_src = v2_src.replace(
            "Some(a) if new.amount == 1 =>",
            "Some(a) =>",
        );
        assert_ne!(v2_unguarded_src, v2_src, "expected guard pattern in order_v2.taut");
        let v2_unguarded = parse(&v2_unguarded_src).unwrap();
        let rep_bad = check_evolution(&v1, &v2_unguarded);
        assert!(
            !rep_bad.safe_to_release,
            "deleting `if new.amount == 1` guard in order_v2.taut must fail V2 GetPut on reachable Some(a): {:?}",
            rep_bad
        );
        let lens_bad = rep_bad.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_bad.reup_proved, Some(false), "{:?}", lens_bad);
    }

    #[test]
    fn round8_2_required_archive_verifies_all_v2_fields_even_with_wrapper_sibling() {
        // Case A: required `Stamp` archive alone must NOT skip V2 GetPut on `qty` (`0..=1` -> `0..=2`, down maps `2 -> 0`)!
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("inv.Item")
pub record Item {
    @evolve.field(1) qty Int where 0 <= self && self <= 1
}
"#,
        )
        .unwrap();
        let v2_stamp_only = parse(
            r#"
import std.evolve
@evolve.schema("inv.Item")
pub record Item {
    @evolve.field(1) qty Int where 0 <= self && self <= 2
}

@evolve.archive
pub record Stamp {
        v Int where self == 0
    }
@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(o Item@v1) (Item@v2, Stamp) {
        (Item@v2 { qty = o.qty }, Stamp { v = 0 })
    }
pub pure fn down(n Item@v2, a Stamp) Item@v1 {
        let q = if n.qty == 2 { 0 } else { n.qty }
        Item@v1 { qty = q }
    }
"#,
        )
        .unwrap();
        let rep_stamp = check_evolution(&v1, &v2_stamp_only);
        assert!(
            !rep_stamp.safe_to_release,
            "required Stamp archive must NOT bypass V2 GetPut on qty=2->0: {:?}",
            rep_stamp
        );
        let lens_stamp = rep_stamp.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_stamp.roundtrip_proved, "{:?}", lens_stamp);
        assert_eq!(lens_stamp.counterexample.get("qty").map(String::as_str), Some("2"));

        // Case B: adding a lossless wrapper on a sibling field `tag` alongside required `Stamp`
        // must STILL check `qty` and reject `qty=2`!
        let v1_two = parse(
            r#"
import std.evolve
@evolve.schema("inv.Item")
pub record Item {
    @evolve.field(1) qty Int where 0 <= self && self <= 1
    @evolve.field(2) tag Int
}
"#,
        )
        .unwrap();
        let v2_stamp_wrap = parse(
            r#"
import std.evolve
pub record Wrap {
    @evolve.field(1) value Int
}

@evolve.schema("inv.Item")
pub record Item {
    @evolve.field(1) qty Int where 0 <= self && self <= 2
    @evolve.field(2) tag Wrap
}

@evolve.archive
pub record Stamp {
        v Int where self == 0
    }
@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(o Item@v1) (Item@v2, Stamp) {
        (Item@v2 { qty = o.qty, tag = Wrap { value = o.tag } }, Stamp { v = 0 })
    }
pub pure fn down(n Item@v2, a Stamp) Item@v1 {
        let q = if n.qty == 2 { 0 } else { n.qty }
        Item@v1 { qty = q, tag = n.tag.value }
    }
"#,
        )
        .unwrap();
        let rep_wrap = check_evolution(&v1_two, &v2_stamp_wrap);
        assert!(
            !rep_wrap.safe_to_release,
            "required Stamp archive + lossless sibling wrapper must STILL reject qty=2->0: {:?}",
            rep_wrap
        );
        let lens_wrap = rep_wrap.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_wrap.roundtrip_proved, "{:?}", lens_wrap);
        assert_eq!(lens_wrap.counterexample.get("qty").map(String::as_str), Some("2"));
    }

    #[test]
    fn round8_3_alias_eq_preserved_across_if_and_match_branches() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("branch.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |body: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{
    x Int
}}

pub type RR = R

impl Eq for R {{
    pure fn eq(self, other R) Bool {{ false }}
}}

impl Eq for RR {{
    pure fn eq(self, other RR) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a RR = R {{ x = 3 }}
    let b R = R {{ x = 4 }}
    {body}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("branch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // 1. `if false { a } else { b }` inherits `then` type `RR` -> `RR.eq` -> `7` (rejects `0`)!
        assert!(check_evolution(&v1, &make_v2("let c = if false { a } else { b }", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("let c = if false { a } else { b }", 0)).safe_to_release);

        // 2. `match false { true => a, false => b }` inherits first arm type `RR` -> `RR.eq` -> `7` (rejects `0`)!
        let match_expr = "let c = match false { true => a\n false => b }";
        assert!(check_evolution(&v1, &make_v2(match_expr, 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(match_expr, 0)).safe_to_release);

        // 3. Reversed control: `if false { b } else { a }` inherits `then` type `R` -> `R.eq` -> `0` (rejects `7`)!
        assert!(check_evolution(&v1, &make_v2("let c = if false { b } else { a }", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("let c = if false { b } else { a }", 7)).safe_to_release);
    }

    #[test]
    fn round8_4_lensless_compat_uses_v2_declared_type_for_predicates() {
        // 1. Scalar `Int` -> `Int64 where self.eq(self)` with `Int.eq = true`, `Int64.eq = self > 0`
        let v1_int = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("pred.Num")
pub record Num {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();
        let v2_i64 = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("pred.Num")
pub record Num {
    @evolve.field(1) v Int64 where self.eq(self)
}
"#,
        )
        .unwrap();
        let rep_i64 = check_evolution(&v1_int, &v2_i64);
        assert!(
            !rep_i64.safe_to_release,
            "Int -> Int64 where self.eq(self) must NOT be HotfixCompatible when Int64.eq checks self > 0: {:?}",
            rep_i64
        );
        assert_eq!(rep_i64.entities[0].verdict, CompatVerdict::NarrowingBreaking);

        // 2. Record alias `R` -> `RR where self.eq(self)` with `R.eq = true`, `RR.eq = self.x > 0`
        let v1_rec = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

pub type RR = R

impl Eq for R {
    pure fn eq(self, other R) Bool { true }
}

impl Eq for RR {
    pure fn eq(self, other RR) Bool { self.x > 0 }
}

@evolve.schema("pred.Holder")
pub record Holder {
    @evolve.field(1) r R
}
"#,
        )
        .unwrap();
        let v2_rec = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

pub type RR = R

impl Eq for R {
    pure fn eq(self, other R) Bool { true }
}

impl Eq for RR {
    pure fn eq(self, other RR) Bool { self.x > 0 }
}

@evolve.schema("pred.Holder")
pub record Holder {
    @evolve.field(1) r RR where self.eq(self)
}
"#,
        )
        .unwrap();
        let rep_rec = check_evolution(&v1_rec, &v2_rec);
        assert!(
            !rep_rec.safe_to_release,
            "R -> RR where self.eq(self) must NOT be HotfixCompatible when RR.eq checks self.x > 0: {:?}",
            rep_rec
        );
        assert_eq!(rep_rec.entities[0].verdict, CompatVerdict::NarrowingBreaking);
    }

    #[test]
    fn round8_5_mixed_int_width_arithmetic_and_cmp_rejected_matching_e0205() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("mix.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let a Int64 = 4
    let b Int8 = 3
    ({expr}) as Int
}}

@evolve.schema("mix.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 7
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, out = compute() }}
    }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // Mixed explicit widths `Int64 + Int8` MUST be rejected (matching compiler E0205)!
        let rep_mixed = check_evolution(&v1, &make_v2("a + b"));
        assert!(
            !rep_mixed.safe_to_release,
            "mixed Int64 + Int8 must be rejected matching E0205: {:?}",
            rep_mixed
        );

        // Explicit cast `a + (b as Int64)` MUST pass!
        let rep_cast = check_evolution(&v1, &make_v2("a + (b as Int64)"));
        assert!(
            rep_cast.safe_to_release,
            "explicitly cast `a + (b as Int64)` must pass: {:?}",
            rep_cast
        );
    }

    #[test]
    fn round9_1_inductive_archive_invariant_blocks_multi_round_reup_data_loss() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("stage.Order")
pub record Order {
    @evolve.field(1) qty Int where self >= 1
}
"#,
        )
        .unwrap();

        // Negative 1: `up` sets stage = 0, each `reup` advances stage 0 -> 1 -> 2, and `down`
        // reverts `qty` to archived `orig` at `stage == 2` -> 2nd reup loses V2 write `qty = 9`!
        let v2_stage2_bug = parse(
            r#"
import std.evolve
@evolve.schema("stage.Order")
pub record Order {
    @evolve.field(1) qty Int where self >= 1
}

@evolve.archive
pub record Staged {
        stage Int where self >= 0
        orig Int where self >= 1
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Staged) {
        (Order@v2 { qty = o.qty }, Staged { stage = 0, orig = o.qty })
    }
pub pure fn down(n Order@v2, a Staged) Order@v1 {
        if a.stage == 2 {
            Order@v1 { qty = a.orig }
        } else {
            Order@v1 { qty = n.qty }
        }
    }
pub pure fn reup(cur Order@v1, prev Staged) (Order@v2, Staged) {
        let next_stage = if prev.stage < 2 { prev.stage + 1 } else { 2 }
        (Order@v2 { qty = cur.qty }, Staged { stage = next_stage, orig = prev.orig })
    }
"#,
        )
        .unwrap();
        let rep_bug = check_evolution(&v1, &v2_stage2_bug);
        assert!(
            !rep_bug.safe_to_release,
            "multi-round reup advancing stage 0->1->2 where stage==2 loses V2 writes must be rejected: {:?}",
            rep_bug
        );
        let lens_bug = rep_bug.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_bug.reup_proved, Some(false), "{:?}", lens_bug);

        // Negative 2: trying to hide `stage == 2` by tightening archive predicate to `stage < 2`
        // MUST fail Law 3b archive induction (`prev.stage = 1 -> next_stage = 2` violates `stage < 2`)!
        let v2_fake_inv = parse(
            r#"
import std.evolve
@evolve.schema("stage.Order")
pub record Order {
    @evolve.field(1) qty Int where self >= 1
}

@evolve.archive
pub record Staged {
        stage Int where 0 <= self && self < 2
        orig Int where self >= 1
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Staged) {
        (Order@v2 { qty = o.qty }, Staged { stage = 0, orig = o.qty })
    }
pub pure fn down(n Order@v2, a Staged) Order@v1 {
        if a.stage == 2 {
            Order@v1 { qty = a.orig }
        } else {
            Order@v1 { qty = n.qty }
        }
    }
pub pure fn reup(cur Order@v1, prev Staged) (Order@v2, Staged) {
        let next_stage = if prev.stage < 2 { prev.stage + 1 } else { 2 }
        (Order@v2 { qty = cur.qty }, Staged { stage = next_stage, orig = prev.orig })
    }
"#,
        )
        .unwrap();
        assert!(
            !check_evolution(&v1, &v2_fake_inv).safe_to_release,
            "non-inductive archive invariant `stage < 2` must fail Law 3b archive validity"
        );

        // Positive control: `down` always preserves `n.qty` (inductively valid for all stages) -> passes!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("stage.Order")
pub record Order {
    @evolve.field(1) qty Int where self >= 1
}

@evolve.archive
pub record Staged {
        stage Int where self >= 0
        orig Int where self >= 1
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Staged) {
        (Order@v2 { qty = o.qty }, Staged { stage = 0, orig = o.qty })
    }
pub pure fn down(n Order@v2, a Staged) Order@v1 {
        Order@v1 { qty = n.qty }
    }
pub pure fn reup(cur Order@v1, prev Staged) (Order@v2, Staged) {
        let next_stage = if prev.stage < 2 { prev.stage + 1 } else { 2 }
        (Order@v2 { qty = cur.qty }, Staged { stage = next_stage, orig = prev.orig })
    }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok).safe_to_release);
    }

    #[test]
    fn round9_2_match_first_arm_pattern_binding_preserves_alias_eq() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("pat.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{
    x Int
}}

pub type RR = R

pub enum Payload {{
    Empty
    Value(RR)
}}

impl Eq for R {{
    pure fn eq(self, other R) Bool {{ false }}
}}

impl Eq for RR {{
    pure fn eq(self, other RR) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let p = Payload.Empty
    let b R = R {{ x = 4 }}
    let c = match p {{
        Value(z) => z
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("pat.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // First arm `Value(z) => z` binds `z: RR` -> static type of `c` is `RR` -> `RR.eq` -> `7`!
        assert!(
            check_evolution(&v1, &make_v2(7)).safe_to_release,
            "match first arm returning pattern-bound `z: RR` must prove flag == 7 matching JIT & AOT"
        );
        assert!(
            !check_evolution(&v1, &make_v2(0)).safe_to_release,
            "match first arm returning pattern-bound `z: RR` must reject flag == 0"
        );
    }

    #[test]
    fn round9_3_compound_lhs_int_literal_keeps_int_source_ty_for_eq_dispatch() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cmp.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expr: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
impl Eq for Int {{
    pure fn eq(self, other Int) Bool {{ false }}
}}

impl Eq for Int8 {{
    pure fn eq(self, other Int8) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a Int8 = 3
    let b = {expr}
    if b.eq(b) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("cmp.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `(1 + 2) + a` (with `a: Int8`) keeps static type `Int` in `lower_interfaces.rs` -> `Int.eq` -> `0`!
        assert!(
            check_evolution(&v1, &make_v2("(1 + 2) + a", 0)).safe_to_release,
            "`(1 + 2) + (a: Int8)` must prove flag == 0 matching JIT & LLVM AOT"
        );
        assert!(
            !check_evolution(&v1, &make_v2("(1 + 2) + a", 7)).safe_to_release,
            "`(1 + 2) + (a: Int8)` must reject flag == 7"
        );

        // Contrast: single literal `1 + a` adopts `Int8` -> `Int8.eq` -> `7`!
        assert!(check_evolution(&v1, &make_v2("1 + a", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("1 + a", 0)).safe_to_release);
    }

    #[test]
    fn round9_4_explicit_eq_checks_arg_against_resolved_method_param_type() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("eqp.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |arg_decl: &str, arg_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
impl Int64 {{
    pure fn eq(self, other Int8) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a Int64 = 4
    {arg_decl}
    if a.eq({arg_expr}) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("eqp.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == 7
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // Passing `Int8` to `Int64.eq(self, other Int8)` MUST pass (returning 7)!
        assert!(
            check_evolution(&v1, &make_v2("let b Int8 = 3", "b")).safe_to_release,
            "passing Int8 to Int64.eq(self, other Int8) must pass"
        );
        // Passing explicit `Int64` to `Int64.eq(self, other Int8)` MUST fail (matches E0205)!
        assert!(
            !check_evolution(&v1, &make_v2("let c Int64 = 3", "c")).safe_to_release,
            "passing Int64 to Int64.eq(self, other Int8) must fail matching E0205"
        );
    }

    #[test]
    fn round9_5_unsigned_arith_accepts_nonneg_const_expr_and_rejects_negative_const_expr() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("u8.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |rhs: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let a UInt8 = 4
    (a + {rhs}) as Int
}}

@evolve.schema("u8.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, out = compute() }}
    }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `a + (1 + 2)` where `a: UInt8 = 4` -> non-negative constant `3` -> `7` passes!
        assert!(
            check_evolution(&v1, &make_v2("(1 + 2)", 7)).safe_to_release,
            "UInt8 + (1 + 2) must be accepted and prove 7"
        );
        // Negative constant `(1 - 2)` on `UInt8` MUST still fail!
        assert!(
            !check_evolution(&v1, &make_v2("(1 - 2)", 3)).safe_to_release,
            "UInt8 + (1 - 2) must be rejected"
        );
    }

    #[test]
    fn round9_6_lensless_compat_preserves_option_and_result_aliases() {
        // 1. `type Choice = Option[Int]` with `impl Eq for Choice { true }` -> HotfixCompatible!
        let v1_opt = parse(
            r#"
import std.evolve
pub type Choice = Option[Int]

impl Eq for Choice {
    pure fn eq(self, other Choice) Bool { true }
}

@evolve.schema("opt.Holder")
pub record Holder {
    @evolve.field(1) c Choice
}
"#,
        )
        .unwrap();
        let v2_opt = parse(
            r#"
import std.evolve
pub type Choice = Option[Int]

impl Eq for Choice {
    pure fn eq(self, other Choice) Bool { true }
}

@evolve.schema("opt.Holder")
pub record Holder {
    @evolve.field(1) c Choice where self.eq(self)
}
"#,
        )
        .unwrap();
        let rep_opt = check_evolution(&v1_opt, &v2_opt);
        assert!(
            rep_opt.safe_to_release && rep_opt.entities[0].verdict == CompatVerdict::HotfixCompatible,
            "type Choice = Option[Int] with Choice.eq = true must be HotfixCompatible: {:?}",
            rep_opt
        );

        // 2. `type Outcome = Result[Int, Int]` with `impl Eq for Outcome { true }` -> HotfixCompatible!
        let v1_res = parse(
            r#"
import std.evolve
pub type Outcome = Result[Int, Int]

impl Eq for Outcome {
    pure fn eq(self, other Outcome) Bool { true }
}

@evolve.schema("res.Holder")
pub record Holder {
    @evolve.field(1) r Outcome
}
"#,
        )
        .unwrap();
        let v2_res = parse(
            r#"
import std.evolve
pub type Outcome = Result[Int, Int]

impl Eq for Outcome {
    pure fn eq(self, other Outcome) Bool { true }
}

@evolve.schema("res.Holder")
pub record Holder {
    @evolve.field(1) r Outcome where self.eq(self)
}
"#,
        )
        .unwrap();
        let rep_res = check_evolution(&v1_res, &v2_res);
        assert!(
            rep_res.safe_to_release && rep_res.entities[0].verdict == CompatVerdict::HotfixCompatible,
            "type Outcome = Result[Int, Int] with Outcome.eq = true must be HotfixCompatible: {:?}",
            rep_res
        );
    }

    #[test]
    fn round10_1_compound_lhs_u64_comparison_matches_signed_runtime_semantics() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("u64cmp.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expr: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let a = (-1) as UInt64
    let b = {expr}
    if b > 0 {{ 7 }} else {{ 0 }}
}}

@evolve.schema("u64cmp.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `(0 + 0) + ((-1) as UInt64)` executes in `I64` at runtime -> `-1 > 0` is `false` -> `0`!
        assert!(
            check_evolution(&v1, &make_v2("(0 + 0) + a", 0)).safe_to_release,
            "(0 + 0) + ((-1) as UInt64) > 0 must prove 0 matching JIT & LLVM AOT"
        );
        assert!(
            !check_evolution(&v1, &make_v2("(0 + 0) + a", 7)).safe_to_release,
            "(0 + 0) + ((-1) as UInt64) > 0 must reject 7"
        );

        // Control: single literal `0 + a` executes in `UInt64` -> `u64::MAX > 0` is `true` -> `7`!
        assert!(check_evolution(&v1, &make_v2("0 + a", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("0 + a", 0)).safe_to_release);
    }

    #[test]
    fn round10_2_match_on_option_and_result_param_preserves_full_decl_ty_on_dead_variant() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("optmatch.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. `fn helper(p Option[RR])` called with `None`: first arm `Some(z) => z` binds `z: RR` -> `7`!
        let make_opt_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Option[RR]) Int {{
    let b R = R {{ x = 4 }}
    let c = match p {{
        Some(z) => z
        None => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("optmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = pick(None) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_opt_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_opt_v2(0)).safe_to_release);

        // 2. `fn helper(p Result[RR, Int])` called with `Err(5)`: first arm `Ok(z) => z` binds `z: RR` -> `7`!
        let make_res_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Result[RR, Int]) Int {{
    let b R = R {{ x = 4 }}
    let c = match p {{
        Ok(z) => z
        Err(_) => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("optmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = pick(Err(5)) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_res_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_res_v2(0)).safe_to_release);
    }

    #[test]
    fn round10_3_inherent_eq_takes_precedence_over_impl_eq_regardless_of_order() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("prec.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let inherent_block = "impl R {\n    pure fn eq(self, other R) Bool { true }\n}";
        let iface_block = "impl Eq for R {\n    pure fn eq(self, other R) Bool { false }\n}";

        for (order_name, first, second) in [
            ("inherent_first", inherent_block, iface_block),
            ("impl_eq_first", iface_block, inherent_block),
        ] {
            for (op_name, cond) in [("method_eq", "a.eq(a)"), ("op_eq", "a == a")] {
                let make_v2 = |expected: i64| {
                    parse(&format!(
                        r#"
import std.evolve
pub record R {{ x Int }}
{first}
{second}

pub pure fn compute() Int {{
    let a = R {{ x = 1 }}
    if {cond} {{ 7 }} else {{ 0 }}
}}

@evolve.schema("prec.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
                    ))
                    .unwrap()
                };
                assert!(
                    check_evolution(&v1, &make_v2(7)).safe_to_release,
                    "inherent eq must beat impl Eq ({order_name}, {op_name}) -> 7"
                );
                assert!(
                    !check_evolution(&v1, &make_v2(0)).safe_to_release,
                    "inherent eq must reject impl Eq result 0 ({order_name}, {op_name})"
                );
            }
        }
    }

    #[test]
    fn round10_4_lensless_added_field_default_coerced_to_declared_field_type() {
        let v1 = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("def.Item")
pub record Item {
    @evolve.field(1) id Int
}
"#,
        )
        .unwrap();

        // Untyped literal default `= 0` on `flag Int64 where self.eq(self)` MUST evaluate
        // `self.eq(self)` using `Int64.eq` (`0 > 0` == false) and reject release!
        let v2_bad_default = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("def.Item")
pub record Item {
    @evolve.field(1) id Int
    @evolve.field(2) flag Int64 where self.eq(self) = 0
}
"#,
        )
        .unwrap();
        let rep_bad = check_evolution(&v1, &v2_bad_default);
        assert!(
            !rep_bad.safe_to_release,
            "default `= 0` on `flag Int64 where self.eq(self)` must be coerced to Int64 and rejected: {:?}",
            rep_bad
        );

        // Positive control: default `= 1` satisfies `Int64.eq` (`1 > 0` == true) -> passes!
        let v2_ok_default = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("def.Item")
pub record Item {
    @evolve.field(1) id Int
    @evolve.field(2) flag Int64 where self.eq(self) = 1
}
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok_default).safe_to_release);
    }

    #[test]
    fn round10_5_container_and_tuple_args_enforce_inner_integer_width_compat() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cont.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. Passing `Option[Int64]` to `Option[Int8]` MUST fail (both `Some(1)` and `None`)!
        let make_opt_v2 = |arg_ty: &str, init: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn take_opt(x Option[Int8]) Int {{
    match x {{
        Some(v) => v as Int
        None => 0
    }}
}}

pub pure fn compute() Int {{
    let a {arg_ty} = {init}
    take_opt(a)
}}

@evolve.schema("cont.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self >= 0
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, out = compute() }} }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(!check_evolution(&v1, &make_opt_v2("Option[Int64]", "Some(1)")).safe_to_release);
        assert!(!check_evolution(&v1, &make_opt_v2("Option[Int64]", "None")).safe_to_release);
        // Untyped literal `Some(1)` infers `Option[Int]`, NOT `Option[Int8]` (matches E0205).
        assert!(!check_evolution(&v1, &make_opt_v2("Option[Int8]", "Some(1)")).safe_to_release);
        assert!(check_evolution(&v1, &make_opt_v2("Option[Int8]", "Some(1 as Int8)")).safe_to_release);

        // 2. Passing `(Int64, Int)` or untyped `(1, 2)` to `(Int8, Int)` MUST fail; `(1 as Int8, 2)` MUST pass!
        let make_tup_v2 = |arg_ty: &str, init: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn take_tup(p (Int8, Int)) Int {{
    (p.0 as Int) + p.1
}}

pub pure fn compute() Int {{
    let t {arg_ty} = {init}
    take_tup(t)
}}

@evolve.schema("cont.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 3
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, out = compute() }} }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(!check_evolution(&v1, &make_tup_v2("(Int64, Int)", "(1, 2)")).safe_to_release);
        assert!(!check_evolution(&v1, &make_tup_v2("(Int8, Int)", "(1, 2)")).safe_to_release);
        assert!(check_evolution(&v1, &make_tup_v2("(Int8, Int)", "(1 as Int8, 2)")).safe_to_release);
    }

    #[test]
    fn round10_6_helper_arg_uses_frontend_kind_for_compound_untyped_lhs_expr() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("arg.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let v2 = parse(
            r#"
import std.evolve
pub pure fn id_i8(x Int8) Int {
    x as Int
}

pub pure fn compute() Int {
    let a Int8 = 3
    id_i8((1 + 1) + a)
}

@evolve.schema("arg.Box")
pub record Box {
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 5
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { v = o.v, out = compute() }
    }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {
        Box@v1 { v = n.v }
    }
"#,
        )
        .unwrap();
        let rep = check_evolution(&v1, &v2);
        assert!(
            rep.safe_to_release,
            "passing `(1 + 1) + (a: Int8)` to `id_i8(x Int8)` must succeed matching JIT & AOT: {:?}",
            rep
        );
    }

    #[test]
    fn round11_1_if_branch_merge_adopts_then_scalar_signedness_and_reinterprets_bits() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("ifsign.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |if_expr: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute(v Int) Int {{
    let a = (-1) as UInt64
    let b = (0 + 0) + a
    if ({if_expr}) > 0 {{ 7 }} else {{ 0 }}
}}

@evolve.schema("ifsign.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute(o.v) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `if false { a: UInt64 } else { b: Int }` adopts `UInt64` signedness -> `u64::MAX > 0` = `true` -> `7`!
        assert!(check_evolution(&v1, &make_v2("if false { a } else { b }", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("if false { a } else { b }", 0)).safe_to_release);

        // Swapped: `if false { b: Int } else { a: UInt64 }` adopts `Int` signedness -> `-1 > 0` = `false` -> `0`!
        assert!(check_evolution(&v1, &make_v2("if false { b } else { a }", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("if false { b } else { a }", 7)).safe_to_release);

        // Symbolic condition: both branches carry `0xFFFF_FFFF_FFFF_FFFF`, interpreted per `then` branch!
        assert!(check_evolution(&v1, &make_v2("if v > 0 { a } else { b }", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("if v > 0 { a } else { b }", 0)).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("if v > 0 { b } else { a }", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("if v > 0 { b } else { a }", 7)).safe_to_release);
    }

    #[test]
    fn round11_2_nested_match_preserves_option_and_result_alias_payload_type() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("nestmatch.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_opt_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(k Int, p Option[RR]) Int {{
    let b R = R {{ x = 4 }}
    let c = match k {{
        1 => match p {{
            Some(z) => z
            _ => b
        }}
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("nestmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(2, None) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_opt_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_opt_v2(0)).safe_to_release);

        let make_res_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(k Int, p Result[RR, Int]) Int {{
    let b R = R {{ x = 4 }}
    let c = match k {{
        1 => match p {{
            Ok(z) => z
            _ => b
        }}
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("nestmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(2, Err(5)) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_res_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_res_v2(0)).safe_to_release);
    }

    #[test]
    fn round11_3_multiple_interfaces_providing_eq_follow_declaration_order() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("twoiface.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let other_impl = "impl Other for R { pure fn eq(self, other R) Bool { true } }";
        let eq_impl = "impl Eq for R { pure fn eq(self, other R) Bool { false } }";

        for (order_name, impls, expected, wrong) in [
            ("other_first", format!("{other_impl}\n{eq_impl}"), 7, 0),
            ("eq_first", format!("{eq_impl}\n{other_impl}"), 0, 7),
        ] {
            for (op_name, cmp_expr) in [("method_eq", "a.eq(a)"), ("op_eq", "a == a")] {
                let make_v2 = |target: i64| {
                    parse(&format!(
                        r#"
import std.evolve
interface Other {{ fn eq(self, other Self) Bool }}
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
{impls}

pub pure fn compute() Int {{
    let a = R {{ x = 1 }}
    if {cmp_expr} {{ 7 }} else {{ 0 }}
}}

@evolve.schema("twoiface.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
                    ))
                    .unwrap()
                };
                assert!(
                    check_evolution(&v1, &make_v2(expected)).safe_to_release,
                    "two interfaces ({order_name}, {op_name}) must prove {expected}"
                );
                assert!(
                    !check_evolution(&v1, &make_v2(wrong)).safe_to_release,
                    "two interfaces ({order_name}, {op_name}) must reject {wrong}"
                );
            }
        }

        // Only `impl Other for R` (without `impl Eq`): `a.eq(a)` succeeds (7), `a == a` fails (E0505).
        let only_other_op = parse(
            r#"
import std.evolve
interface Other { fn eq(self, other Self) Bool }
pub record R { x Int }
impl Other for R { pure fn eq(self, other R) Bool { true } }
pub pure fn compute() Int { let a = R { x = 1 }; if a == a { 7 } else { 0 } }
@evolve.schema("twoiface.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, flag = compute() } }
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &only_other_op).safe_to_release);
    }

    #[test]
    fn round11_4_container_non_integer_type_arg_mismatch_rejected_even_on_inactive_variant() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("contty.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. `Option[Bool]` with `None` passed to `Option[Int8]` MUST be rejected (E0205).
        let opt_bool_to_i8 = parse(
            r#"
import std.evolve
pub pure fn take_opt(x Option[Int8]) Int {
    match x {
        Some(v) => v as Int
        None => 0
    }
}
pub pure fn compute() Int {
    let a Option[Bool] = None
    take_opt(a)
}
@evolve.schema("contty.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &opt_bool_to_i8).safe_to_release);

        // 2. `Result[Int8, Text]` with `Ok(1 as Int8)` passed to `Result[Int8, Bool]` MUST be rejected (E0205).
        let res_text_to_bool = parse(
            r#"
import std.evolve
pub pure fn take_res(r Result[Int8, Bool]) Int {
    match r {
        Ok(v) => v as Int
        Err(_) => 0
    }
}
pub pure fn compute() Int {
    let r Result[Int8, Text] = Ok(1 as Int8)
    take_res(r)
}
@evolve.schema("contty.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &res_text_to_bool).safe_to_release);

        // 3. Positive control: matching `Result[Int8, Bool]` with `Ok(1 as Int8)` passes!
        let res_ok = parse(
            r#"
import std.evolve
pub pure fn take_res(r Result[Int8, Bool]) Int {
    match r {
        Ok(v) => v as Int
        Err(_) => 0
    }
}
pub pure fn compute() Int {
    let r Result[Int8, Bool] = Ok(1 as Int8)
    take_res(r)
}
@evolve.schema("contty.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 1 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &res_ok).safe_to_release);
    }

    #[test]
    fn round11_5_compound_int_expr_equality_and_let_bound_narrow_arg_enforce_e0205() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("eqint.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |body: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
{body}
}}
@evolve.schema("eqint.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `b = (0 + 0) + a` infers `Int`; `b == a` and `((0 + 0) + a) == a` MUST fail (E0205)!
        assert!(
            !check_evolution(
                &v1,
                &make_v2("let a = (-1) as UInt64\nlet b = (0 + 0) + a\nif b == a { 7 } else { 0 }", 7)
            )
            .safe_to_release
        );
        assert!(
            !check_evolution(
                &v1,
                &make_v2("let a = (-1) as UInt64\nif ((0 + 0) + a) == a { 7 } else { 0 }", 7)
            )
            .safe_to_release
        );

        // Positive controls: explicit `(b as UInt64) == a` and single-literal `(0 + a) == a` pass -> 7!
        assert!(
            check_evolution(
                &v1,
                &make_v2(
                    "let a = (-1) as UInt64\nlet b = (0 + 0) + a\nif (b as UInt64) == a { 7 } else { 0 }",
                    7
                )
            )
            .safe_to_release
        );
        assert!(
            check_evolution(
                &v1,
                &make_v2("let a = (-1) as UInt64\nif (0 + a) == a { 7 } else { 0 }", 7)
            )
            .safe_to_release
        );

        // `let b = (1 + 1) + a` infers `Int`, so `id_i8(b)` MUST fail (E0205), while inline `id_i8((1 + 1) + a)` passes!
        let let_b_i8_bad = parse(
            r#"
import std.evolve
pub pure fn id_i8(x Int8) Int { x as Int }
pub pure fn compute() Int {
    let a Int8 = 3
    let b = (1 + 1) + a
    id_i8(b)
}
@evolve.schema("eqint.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 5 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, flag = compute() } }
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &let_b_i8_bad).safe_to_release);
    }

    #[test]
    fn round12_1_match_returning_tuple_adopts_element_alias_eq_type() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("tupmatch.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Option[RR]) Int {{
    let b R = R {{ x = 4 }}
    let t = match p {{
        Some(z) => (z, 1)
        _ => (b, 1)
    }}
    if t.0.eq(t.0) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("tupmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(None) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(0)).safe_to_release);
    }

    #[test]
    fn round12_2_if_typed_none_else_some_b_preserves_option_alias_payload_on_match() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("ifopt.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |cond: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(v Int) Int {{
    let a Option[RR] = None
    let b R = R {{ x = 4 }}
    let t = if {cond} {{ a }} else {{ Some(b) }}
    match t {{
        Some(x) => if x.eq(x) {{ 7 }} else {{ 0 }}
        None => 7
    }}
}}

@evolve.schema("ifopt.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(o.v) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        // Static `false`: `adopt_source_ty` aligns `Some(b)` payload to `RR`!
        assert!(check_evolution(&v1, &make_v2("false", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("false", 0)).safe_to_release);
        // Symbolic condition: `merge_sym` + `match_pattern` align `Some(b)` payload to `RR`!
        assert!(check_evolution(&v1, &make_v2("v > 0", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("v > 0", 0)).safe_to_release);
    }

    #[test]
    fn round12_3_match_first_arm_let_tuple_destructure_preserves_alias_eq() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("lettup.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Option[RR]) Int {{
    let b R = R {{ x = 4 }}
    let c = match p {{
        Some(z) => {{
            let (inner, _i) = (z, 1)
            inner
        }}
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("lettup.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(None) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(0)).safe_to_release);
    }

    #[test]
    fn round12_4_pure_helper_return_type_enforces_static_compatibility() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("retchk.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. Scalar return mismatch: `Int64` returned as `Int8` MUST fail (E0205).
        let scalar_bad = parse(
            r#"
import std.evolve
pub pure fn f(x Int64) Int8 { x }
pub pure fn compute() Int { f(7 as Int64) as Int }
@evolve.schema("retchk.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 7 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &scalar_bad).safe_to_release);

        // 2. Tuple return mismatch: `(Int64, Int)` returned as `(Int8, Int)` MUST fail (E0205).
        let tup_bad = parse(
            r#"
import std.evolve
pub pure fn f(x Int64) (Int8, Int) { (x, 1) }
pub pure fn compute() Int { (f(7 as Int64).0 as Int) }
@evolve.schema("retchk.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 7 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &tup_bad).safe_to_release);

        // 3. Container return mismatch: `Option[Bool]` (None) returned as `Option[Int8]` MUST fail (E0205).
        let opt_bad = parse(
            r#"
import std.evolve
pub pure fn f(x Option[Bool]) Option[Int8] { x }
pub pure fn compute() Int {
    let a Option[Bool] = None
    match f(a) { Some(v) => v as Int  None => 0 }
}
@evolve.schema("retchk.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 0 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &opt_bad).safe_to_release);

        // 4. Positive controls: explicit cast & untyped literal return pass!
        let ok_ret = parse(
            r#"
import std.evolve
pub pure fn f(x Int64) Int8 { x as Int8 }
pub pure fn g() Int8 { 7 }
pub pure fn compute() Int { (f(3 as Int64) as Int) + (g() as Int) }
@evolve.schema("retchk.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 10 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &ok_ret).safe_to_release);
    }

    #[test]
    fn round12_5_user_enum_constructor_enforces_payload_arg_type_compat() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("enumarg.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |arg_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub enum Payload {{
    Value(Int8)
}}

pub pure fn compute() Int {{
    let p = Payload.Value({arg_expr})
    match p {{
        Value(x) => x as Int
    }}
}}

@evolve.schema("enumarg.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 7
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, out = compute() }} }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("7 as Int64")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("7")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("7 as Int8")).safe_to_release);
    }

    #[test]
    fn round12_6_match_argument_propagates_expected_narrow_int_kind() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("matchi8.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let v2_ok = parse(
            r#"
import std.evolve
pub pure fn id_i8(v Int8) Int { v as Int }
pub pure fn compute() Int {
    id_i8(match true {
        true => 3
        _ => 4
    })
}

@evolve.schema("matchi8.Box")
pub record Box {
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 3
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok).safe_to_release);

        // Negative control: first arm explicitly `Int64` MUST still be rejected (E0205).
        let v2_bad = parse(
            r#"
import std.evolve
pub pure fn id_i8(v Int8) Int { v as Int }
pub pure fn compute() Int {
    id_i8(match false {
        true => 3 as Int64
        _ => 4
    })
}

@evolve.schema("matchi8.Box")
pub record Box {
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 4
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &v2_bad).safe_to_release);
    }

    #[test]
    fn round13_1_mismatched_record_types_in_const_if_and_single_arm_match_fail_closed() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("recmix.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. `if false { A } else { B }` -> `.a` MUST fail closed (neither 4 nor 3 may pass!).
        let make_if_v2 = |cond: &str, then_expr: &str, else_expr: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record A {{ a Int, b Int }}
pub record B {{ b Int, a Int }}
pub pure fn compute() Int {{
    let q = if {cond} {{ {then_expr} }} else {{ {else_expr} }}
    q.a
}}
@evolve.schema("recmix.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(!check_evolution(&v1, &make_if_v2("false", "A { a = 1, b = 2 }", "B { b = 3, a = 4 }", 4)).safe_to_release);
        assert!(!check_evolution(&v1, &make_if_v2("false", "A { a = 1, b = 2 }", "B { b = 3, a = 4 }", 3)).safe_to_release);
        assert!(!check_evolution(&v1, &make_if_v2("true", "A { a = 1, b = 2 }", "B { b = 3, a = 4 }", 1)).safe_to_release);
        // Positive control: both branches return `A` -> 4 passes!
        assert!(check_evolution(&v1, &make_if_v2("false", "A { a = 1, b = 2 }", "A { a = 4, b = 3 }", 4)).safe_to_release);

        // 2. Single-reachable-arm `match` returning `A` on dead arm and `B` on live arm MUST fail closed!
        let make_match_v2 = |arm2: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record A {{ a Int, b Int }}
pub record B {{ b Int, a Int }}
pub pure fn compute() Int {{
    let q = match 2 {{
        1 => A {{ a = 1, b = 2 }}
        _ => {arm2}
    }}
    q.a
}}
@evolve.schema("recmix.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(!check_evolution(&v1, &make_match_v2("B { b = 3, a = 4 }", 4)).safe_to_release);
        assert!(!check_evolution(&v1, &make_match_v2("B { b = 3, a = 4 }", 3)).safe_to_release);
        assert!(check_evolution(&v1, &make_match_v2("A { a = 4, b = 3 }", 4)).safe_to_release);
    }

    #[test]
    fn round13_2_some_alias_in_then_branch_is_not_overwritten_by_else_option_base() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("somefirst.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(k Bool, a RR, t Option[R]) Int {{
    let q = if k {{ Some(a) }} else {{ t }}
    match q {{
        Some(x) => if x.eq(x) {{ 7 }} else {{ 0 }}
        None => 7
    }}
}}

@evolve.schema("somefirst.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let a RR = R {{ x = 1 }}
        let t Option[R] = Some(R {{ x = 2 }})
        Box@v2 {{ v = o.v, flag = pick(o.v > 0, a, t) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(0)).safe_to_release);
    }

    #[test]
    fn round13_3_let_tuple_explicit_type_annotation_preserved_in_dead_and_live_arms() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("lettupann.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |ann: &str, call_arg: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Option[R]) Int {{
    let b R = R {{ x = 4 }}
    let c = match p {{
        Some(z) => {{
            let (inner, _i) ({ann}, Int) = (z, 1)
            inner
        }}
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("lettupann.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick({call_arg}) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        // Dead first arm with explicit `(RR, Int)` annotation -> RR.eq -> 7!
        assert!(check_evolution(&v1, &make_v2("RR", "None", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("RR", "None", 0)).safe_to_release);
        // Live first arm with explicit `(RR, Int)` annotation -> RR.eq -> 7!
        assert!(check_evolution(&v1, &make_v2("RR", "Some(R { x = 1 })", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("RR", "Some(R { x = 1 })", 0)).safe_to_release);
        // Control: explicit `(R, Int)` annotation -> R.eq -> 0!
        assert!(check_evolution(&v1, &make_v2("R", "None", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("R", "None", 7)).safe_to_release);
    }

    #[test]
    fn round13_4_builtin_option_and_result_constructors_enforce_arity() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("ctarity.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |ctor_expr: &str, match_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let q = {ctor_expr}
    {match_expr}
}}
@evolve.schema("ctarity.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("Some(1, 2)", "match q { None => 0  _ => 7 }")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Some()", "match q { None => 0  _ => 7 }")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Ok(1, 2)", "match q { Err(_) => 0  _ => 7 }")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Err()", "match q { Ok(_) => 0  _ => 7 }")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("Some(1)", "match q { None => 0  _ => 7 }")).safe_to_release);
    }

    #[test]
    fn round13_5_helper_return_propagates_expected_int8_through_bare_literal_lhs_and_compound_rhs() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("reti8.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let v2_ok = parse(
            r#"
import std.evolve
pub pure fn f() Int8 {
    let a Int8 = 3
    1 + ((1 + 1) + a)
}
pub pure fn compute() Int { f() as Int }
@evolve.schema("reti8.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 6 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok).safe_to_release);

        // Negative control: `1 + (a: Int64)` returned as `Int8` MUST still fail (E0205).
        let v2_bad = parse(
            r#"
import std.evolve
pub pure fn f() Int8 {
    let a Int64 = 3
    1 + a
}
pub pure fn compute() Int { f() as Int }
@evolve.schema("reti8.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 4 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &v2_bad).safe_to_release);
    }

    #[test]
    fn round14_1_uint64_match_negative_int_literal_matches_64bit_bit_pattern() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("u64pat.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |ty_name: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let a = (-1) as {ty_name}
    match a {{
        -1 => 7
        _ => 0
    }}
}}
@evolve.schema("u64pat.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `(-1) as UInt64` has bit-pattern `0xFFFF_FFFF_FFFF_FFFF`, matching `-1` in JIT & AOT -> 7!
        assert!(check_evolution(&v1, &make_v2("UInt64", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("UInt64", 0)).safe_to_release);
        // `(-1) as UInt8` is zero-extended `255` (`0x0000_0000_0000_00FF`), does NOT match `-1` -> 0!
        assert!(check_evolution(&v1, &make_v2("UInt8", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("UInt8", 7)).safe_to_release);
    }

    #[test]
    fn round14_2_result_if_branch_keeps_first_branch_any_without_stealing_else_alias() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("resany.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |then_expr: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(k Bool, t Result[Int, RR]) Int {{
    let b R = R {{ x = 4 }}
    let q = if k {{ {then_expr} }} else {{ t }}
    let y = match q {{
        Err(v) => v
        _ => b
    }}
    if y.eq(y) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("resany.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let rr RR = R {{ x = 1 }}
        let t Result[Int, RR] = Err(rr)
        Box@v2 {{ v = o.v, flag = pick(o.v > 0, t) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // Bare `Ok(1)` infers `Result[Int, Any]`, so `match q` skips `Err(v: Any)` and uses `b: R` -> 0!
        assert!(check_evolution(&v1, &make_v2("Ok(1)", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Ok(1)", 7)).safe_to_release);

        // Explicit `Result[Int, RR]` annotation preserves `RR` -> 7!
        let annotated = "{ let r Result[Int, RR] = Ok(1); r }";
        assert!(check_evolution(&v1, &make_v2(annotated, 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(annotated, 0)).safe_to_release);
    }

    #[test]
    fn round14_3_dead_match_arm_bitwise_exprs_preserve_static_int64_eq_and_unknown_fails_closed() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("bitarm.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        for arm_expr in ["z & z", "z | z", "z ^ z", "z << 0", "z >> 0", "~z", "1 & z"] {
            let make_v2 = |target: i64| {
                parse(&format!(
                    r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}

pub pure fn pick(p Option[Int64]) Int {{
    let b Int = 1
    let y = match p {{
        Some(z) => {arm_expr}
        _ => b
    }}
    if y.eq(y) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("bitarm.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(None) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
                ))
                .unwrap()
            };
            assert!(
                check_evolution(&v1, &make_v2(7)).safe_to_release,
                "dead arm `{arm_expr}` on Option[Int64] must select Int64.eq -> 7"
            );
            assert!(
                !check_evolution(&v1, &make_v2(0)).safe_to_release,
                "dead arm `{arm_expr}` on Option[Int64] must reject Int.eq -> 0"
            );
        }

        // Fail-closed check: an unrecognized expression in a dead first arm MUST fail closed,
        // never silently skipping to the second arm!
        let v2_unknown_arm = parse(
            r#"
import std.evolve
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
pub pure fn pick(p Option[Int64]) Int {
    let b Int = 1
    let y = match p {
        Some(z) => z.unknown_method()
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
@evolve.schema("bitarm.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 0 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, flag = pick(None) } }
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &v2_unknown_arm).safe_to_release);
    }

    #[test]
    fn round14_4_single_reachable_arm_match_rejects_mismatched_record_versions() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("vermix.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) b Int
}
"#,
        )
        .unwrap();

        let make_v2 = |arm1_ver: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("vermix.E")
pub record E {{
    @evolve.field(2) b Int
    @evolve.field(1) a Int
}}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {{
        let p Option[Int] = None
        let q = match p {{
            Some(_) => E@{arm1_ver} {{ a = o.a, b = o.b }}
            _ => E@v2 {{ b = o.b, a = o.a }}
        }}
        E@v2 {{ b = q.b, a = q.a }}
    }}
pub pure fn down(n E@v2) E@v1 {{
        E@v1 {{ a = n.a, b = n.b }}
    }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("v1")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("v2")).safe_to_release);
    }

    #[test]
    fn round14_5_none_call_rejected_matching_e0201_e0207() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("nonecall.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |init_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let q Option[Int] = {init_expr}
    match q {{
        Some(x) => x
        None => 7
    }}
}}
@evolve.schema("nonecall.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("None()")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Option.None()")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("None")).safe_to_release);
    }

    #[test]
    fn round15_1_nested_match_preserves_static_any_from_result_err_binding() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("anynest.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}

pub pure fn pick(t Result[Int, Int64], p Option[Int]) Int {{
    let b Int = 1
    let q = if false {{ Ok(1) }} else {{ t }}
    let y = match q {{
        Err(v) => match p {{
            Some(_) => v
            _ => b
        }}
        _ => b
    }}
    if y.eq(y) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("anynest.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let t Result[Int, Int64] = Err(5 as Int64)
        Box@v2 {{ v = o.v, flag = pick(t, None) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `q` has static type `Result[Int, Any]`, so `Err(v)` binds `v: Any`; nested `match p`
        // skips `Some(_) => v` (Any) and selects `_ => b` (`Int`), dispatching `Int.eq` -> `0`!
        assert!(check_evolution(&v1, &make_v2(0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(7)).safe_to_release);
    }

    #[test]
    fn round15_2_unversioned_v2_record_lit_rejected_when_mixed_with_v1_in_dead_match_arm() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("unvermix.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) b Int
}
"#,
        )
        .unwrap();

        // Dead arm constructs `E@v1`, live arm constructs unversioned `E { ... }` (resolving to V2).
        // Must be rejected identically to `E@v1` vs `E@v2`!
        let make_v2 = |arm1: &str, arm2: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("unvermix.E")
pub record E {{
    @evolve.field(2) b Int
    @evolve.field(1) a Int
}}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {{
        let p Option[Int] = None
        let q = match p {{
            Some(_) => {arm1}
            _ => {arm2}
        }}
        E@v2 {{ b = q.b, a = q.a }}
    }}
pub pure fn down(n E@v2) E@v1 {{
        E@v1 {{ a = n.a, b = n.b }}
    }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("E@v1 { a = o.a, b = o.b }", "E { b = o.b, a = o.a }")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("E { b = o.b, a = o.a }", "E@v1 { a = o.a, b = o.b }")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("E@v2 { b = o.b, a = o.a }", "E { b = o.b, a = o.a }")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("E { b = o.b, a = o.a }", "E { b = o.b, a = o.a }")).safe_to_release);
    }

    #[test]
    fn round15_3_dead_match_arm_rejects_illegal_none_and_option_none_calls() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("deadnone.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |dead_arm_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let p Option[Int] = None
    let q = match p {{
        None => None
        Some(_) => {dead_arm_expr}
    }}
    match q {{ Some(x) => x  None => 7 }}
}}
@evolve.schema("deadnone.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("None()")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Option.None()")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Some(1, 2)")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("None")).safe_to_release);
    }

    #[test]
    fn round15_4_explicitly_declared_pure_fn_none_is_resolved_and_called() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("fnnone.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn None() Option[Int] {{ Some(7) }}
pub pure fn compute() Int {{
    let q = None()
    match q {{
        Some(x) => x
        None => 0
    }}
}}
@evolve.schema("fnnone.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(check_evolution(&v1, &make_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(0)).safe_to_release);
    }

    #[test]
    fn round16_1_tuple_payload_preserves_static_any_in_nested_match() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("tupany.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}

pub pure fn pick(t Result[Int, (Int64, Int)], p Option[Int]) Int {{
    let b (Int, Int) = (1, 2)
    let q = if false {{ Ok(1) }} else {{ t }}
    let y = match q {{
        Err(v) => match p {{
            Some(_) => v
            _ => b
        }}
        _ => b
    }}
    if y.0.eq(y.0) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("tupany.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let t Result[Int, (Int64, Int)] = Err((5 as Int64, 6))
        Box@v2 {{ v = o.v, flag = pick(t, None) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `q` has static type `Result[Int, Any]`, so tuple payload `v` carries static `Any`;
        // inner `match p` skips `v` and adopts `b: (Int, Int)`, dispatching `Int.eq` -> `0`.
        assert!(check_evolution(&v1, &make_v2(0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(7)).safe_to_release);
    }

    #[test]
    fn round16_2_if_true_and_false_and_symbolic_fallback_when_then_is_any() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("ifany.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |cond_expr: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}

pub pure fn pick(t Result[Int, Int64], p Option[Int], k Bool) Int {{
    let b Int64 = 3 as Int64
    let c Int = 1
    let q = if false {{ Ok(1) }} else {{ t }}
    let z = match q {{
        Err(v) => {{
            let y = if {cond_expr} {{ v }} else {{ b }}
            match p {{
                Some(_) => y
                _ => c
            }}
        }}
        _ => c
    }}
    if z.eq(z) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("ifany.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let t Result[Int, Int64] = Err(5 as Int64)
        Box@v2 {{ v = o.v, flag = pick(t, None, o.v > 0) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `if true/false/k { v: Any } else { b: Int64 }` infers `y: Int64`;
        // subsequent `match p { Some(_) => y, _ => c }` adopts `Int64.eq` -> `7`!
        for cond in ["true", "false", "k"] {
            assert!(
                check_evolution(&v1, &make_v2(cond, 7)).safe_to_release,
                "expected safe_to_release for cond={cond} with flag==7"
            );
            assert!(
                !check_evolution(&v1, &make_v2(cond, 0)).safe_to_release,
                "expected rejection for cond={cond} with flag==0"
            );
        }
    }

    #[test]
    fn round16_3_user_fn_shadowing_some_ok_err_keeps_compiler_static_type_inference() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("shadow.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let cases = [
            (
                "Some",
                r#"
pub pure fn Some(x Int) Option[Int64] { None }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Some(7)
    let y = match p {
        Some(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            ),
            (
                "Ok",
                r#"
pub pure fn Ok(x Int) Result[Int64, Int] { Err(0) }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Ok(7)
    let y = match p {
        Ok(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            ),
            (
                "Err",
                r#"
pub pure fn Err(x Int) Result[Int, Int64] { Ok(0) }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Err(7)
    let y = match p {
        Err(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            ),
        ];

        for (label, fn_defs) in cases {
            let make_v2 = |target: i64| {
                parse(&format!(
                    r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}
{fn_defs}
@evolve.schema("shadow.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
                ))
                .unwrap()
            };

            assert!(
                check_evolution(&v1, &make_v2(7)).safe_to_release,
                "{label}: unified user-fn precedence infers declared return type Option[Int64]/Result[...] so Int64.eq -> 7"
            );
            assert!(
                !check_evolution(&v1, &make_v2(0)).safe_to_release,
                "{label}: must reject Int.eq result 0"
            );
        }
    }

    #[test]
    fn round16_4_dead_arm_cast_and_annotated_let_and_ops_reject_illegal_calls() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("deadcast.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |dead_arm_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let p Option[Int] = None
    match p {{
        None => 7
        Some(_) => {dead_arm_expr}
    }}
}}
@evolve.schema("deadcast.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("None() as Int")).safe_to_release);
        assert!(
            !check_evolution(&v1, &make_v2("{ let q Option[Int] = Option.None(); 7 }"))
                .safe_to_release
        );
        assert!(
            !check_evolution(
                &v1,
                &make_v2("{ let (q, _) (Option[Int], Int) = (Option.None(), 1); 7 }")
            )
            .safe_to_release
        );
        assert!(
            !check_evolution(&v1, &make_v2("if None() == None { 7 } else { 7 }")).safe_to_release
        );
        assert!(
            !check_evolution(&v1, &make_v2("if !None() { 7 } else { 7 }")).safe_to_release
        );
        assert!(
            check_evolution(&v1, &make_v2("{ let q Option[Int] = None; 7 }")).safe_to_release
        );
    }

    #[test]
    fn round16_5_match_record_version_mismatch_rejected_regardless_of_dead_arm_position() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("verpos.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) b Int
}
"#,
        )
        .unwrap();

        let make_v2 = |arm1: &str, arm2: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("verpos.E")
pub record E {{
    @evolve.field(2) b Int
    @evolve.field(1) a Int
}}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {{
        let p Option[Int] = None
        let q = match p {{
            None => {arm1}
            Some(_) => {arm2}
        }}
        E@v2 {{ b = q.b, a = q.a }}
    }}
pub pure fn down(n E@v2) E@v1 {{
        E@v1 {{ a = n.a, b = n.b }}
    }}
"#
            ))
            .unwrap()
        };

        // Reachable arm 1 is V2 (`E { ... }` or `E@v2 { ... }`), dead arm 2 is `E@v1 { ... }`!
        assert!(
            !check_evolution(
                &v1,
                &make_v2("E { b = o.b, a = o.a }", "E@v1 { a = o.a, b = o.b }")
            )
            .safe_to_release
        );
        assert!(
            !check_evolution(
                &v1,
                &make_v2("E@v2 { b = o.b, a = o.a }", "E@v1 { a = o.a, b = o.b }")
            )
            .safe_to_release
        );
        // Valid controls where both arms are V2 must pass.
        assert!(
            check_evolution(
                &v1,
                &make_v2("E { b = o.b, a = o.a }", "E@v2 { b = o.b, a = o.a }")
            )
            .safe_to_release
        );
        assert!(
            check_evolution(
                &v1,
                &make_v2("E { b = o.b, a = o.a }", "E { b = o.b, a = o.a }")
            )
            .safe_to_release
        );
    }

    #[test]
    fn pure_fn_migration_attribute_registration_verified_end_to_end() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // 1. Positive control: pure `upgrade` + `downgrade` registered via `@evolve.migration(...)`
        //    WITHOUT any `evolution` DSL block!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

pub enum OrderArchive {
    WasZero,
    Unchanged,
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order, retain = ["note"])
pub pure fn upgrade_order(old Order@v1) (Order@v2, OrderArchive) {
    if old.amount == 0 {
        (Order@v2 { amount = 1, note = None }, WasZero)
    } else {
        (Order@v2 { amount = old.amount, note = None }, Unchanged)
    }
}

pub pure fn downgrade_order(cur Order@v2, mark OrderArchive) Order@v1 {
    match mark {
        WasZero if cur.amount == 1 => Order@v1 { amount = 0 }
        _ => Order@v1 { amount = cur.amount }
    }
}
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "valid @evolve.migration pure fn registration must pass: {:?}",
            rep_ok
        );
        let lens = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens.totality_proved && lens.roundtrip_proved);

        // 2. Negative control: buggy downgrade forgets WasZero case -> Z3 counterexample!
        let v2_buggy = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

pub enum OrderArchive {
    WasZero,
    Unchanged,
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order, retain = ["note"])
pub pure fn upgrade_order(old Order@v1) (Order@v2, OrderArchive) {
    if old.amount == 0 {
        (Order@v2 { amount = 1, note = None }, WasZero)
    } else {
        (Order@v2 { amount = old.amount, note = None }, Unchanged)
    }
}

pub pure fn downgrade_order(cur Order@v2, mark OrderArchive) Order@v1 {
    Order@v1 { amount = cur.amount }
}
"#,
        )
        .unwrap();
        let rep_bad = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_bad.safe_to_release,
            "buggy @evolve.migration downgrade must be rejected: {:?}",
            rep_bad
        );
        assert!(!rep_bad.entities[0].lens_verified.as_ref().unwrap().roundtrip_proved);

        // 3. Negative control: impure `@evolve.migration` function must fail closed!
        let v2_impure = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order)
pub fn upgrade_order(old Order@v1) Order@v2 {
    Order@v2 { amount = old.amount + 1 }
}

pub pure fn downgrade_order(cur Order@v2) Order@v1 {
    Order@v1 { amount = cur.amount - 1 }
}
"#,
        )
        .unwrap();
        let rep_impure = check_evolution(&v1, &v2_impure);
        assert!(
            !rep_impure.safe_to_release,
            "impure @evolve.migration fn must fail closed: {:?}",
            rep_impure
        );
    }
