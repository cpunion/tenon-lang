use taut_syntax::parse;
use taut_verify::check_program;

#[test]
fn io_capability_effects_allow_subset_and_reject_violations_fail_closed() {
    // 1. Valid capability hierarchy: `io[Fs, Env]` calling `pure`, `io[Fs]`, `sys_file_exists`, `sys_env`
    let valid_src = r#"
pub pure fn pure_double(x Int) Int {
    x * 2
}

pub fn check_path(p Text) Bool / io[Fs] {
    sys_fs_exists(p)
}

pub fn read_cfg() Int / io[Fs, Env] {
    let home = sys_env("HOME")
    let ok = check_path(home)
    if ok { pure_double(21) } else { 0 }
}

pub fn empty_caps_only_pure(x Int) Int / io[] {
    pure_double(x)
}
"#;
    let prog = parse(valid_src).expect("parse valid io[Cap] program");
    let rep = check_program(&prog);
    assert!(
        rep.ok,
        "valid io[Cap] program should pass verification, got: {:?}",
        rep.diagnostics
    );

    // 2. Negative control: `io[Fs]` calling `sys_env` (`io[Env]`) -> E0860
    let bad_env = r#"
pub fn fs_only() Text / io[Fs] {
    sys_env("HOME")
}
"#;
    let rep_env = check_program(&parse(bad_env).expect("parse bad_env"));
    assert!(!rep_env.ok, "io[Fs] calling sys_env must fail closed");
    assert!(
        rep_env.diagnostics.iter().any(|d| d.code == "E0860"),
        "expected E0860, got: {:?}",
        rep_env.diagnostics
    );

    // 3. Negative control: `io[Fs]` calling unrestricted impure wrapper -> E0860
    let bad_wrapper = r#"
pub fn sneaky_io() {
    print("leak")
}

pub fn fs_only() / io[Fs] {
    sneaky_io()
}
"#;
    let rep_wrap = check_program(&parse(bad_wrapper).expect("parse bad_wrapper"));
    assert!(!rep_wrap.ok, "io[Fs] calling unrestricted impure fn must fail closed");
    assert!(
        rep_wrap.diagnostics.iter().any(|d| d.code == "E0860"),
        "expected E0860, got: {:?}",
        rep_wrap.diagnostics
    );

    // 4. Negative control: `io[]` calling `println` (`io[Stdio]`) -> E0860
    let bad_stdio = r#"
pub fn zero_io() / io[] {
    print("nope")
}
"#;
    let rep_stdio = check_program(&parse(bad_stdio).expect("parse bad_stdio"));
    assert!(!rep_stdio.ok, "io[] calling println must fail closed");
    assert!(
        rep_stdio.diagnostics.iter().any(|d| d.code == "E0860"),
        "expected E0860, got: {:?}",
        rep_stdio.diagnostics
    );

    // 5. Negative control: `io[Clock]` calling `io[Clock, Net]` helper -> E0860
    let bad_superset = r#"
pub fn clock_and_net() Int / io[Clock, Net] {
    time_now_ms()
}

pub fn clock_only() Int / io[Clock] {
    clock_and_net()
}
"#;
    let rep_sup = check_program(&parse(bad_superset).expect("parse bad_superset"));
    assert!(!rep_sup.ok, "io[Clock] calling io[Clock, Net] must fail closed");
    assert!(
        rep_sup.diagnostics.iter().any(|d| d.code == "E0860"),
        "expected E0860, got: {:?}",
        rep_sup.diagnostics
    );
}

#[test]
fn phase_store_enforces_no_await_no_structural_mutation_no_view_escape() {
    // 1. Valid `phase(store)` and `phase store` plus identifier `phase` compatibility
    let valid_src = r#"
pub record MiniStore {
    items List[Int]
}

impl MiniStore {
    pub pure fn get_at(self, idx Int) Int {
        if idx >= 0 && idx < len(self.items) { self.items[idx] } else { 0 }
    }
    pub pure fn values(self) List[Int] {
        self.items
    }
    pub fn remove(inout self, idx Int) Int {
        idx
    }
}

pub fn valid_phase_usage() Int {
    let phase = 10
    let st = MiniStore { items = [10, 20, 30] }
    var total = phase
    phase(st) {
        let a = st.get_at(0)
        let b = st.get_at(2)
        total = total + a + b
    }
    phase st {
        total = total + st.get_at(1)
    }
    total
}
"#;
    let rep_ok = check_program(&parse(valid_src).expect("parse valid phase"));
    assert!(
        rep_ok.ok,
        "valid phase(store) program should pass verification, got: {:?}",
        rep_ok.diagnostics
    );

    // 2. Negative control E0861: `await` inside `phase(st)`
    let bad_await = r#"
pub record MiniStore { items List[Int] }

pub async fn tick() Int { 1 }

pub async fn bad_await_in_phase() Int {
    let st = MiniStore { items = [1, 2] }
    var x = 0
    phase(st) {
        x = await tick()
    }
    x
}
"#;
    let rep_await = check_program(&parse(bad_await).expect("parse bad_await"));
    assert!(!rep_await.ok, "await inside phase(...) must fail closed");
    assert!(
        rep_await.diagnostics.iter().any(|d| d.code == "E0861"),
        "expected E0861, got: {:?}",
        rep_await.diagnostics
    );

    // 3. Negative control E0862: structural mutation (`st.remove(...)` and reassignment) inside `phase(st)`
    let bad_remove = r#"
pub record MiniStore { items List[Int] }

impl MiniStore {
    pub fn remove(inout self, idx Int) Int { idx }
}

pub fn bad_remove_in_phase() Int {
    var st = MiniStore { items = [1, 2, 3] }
    phase(st) {
        let _ = st.remove(0)
    }
    0
}
"#;
    let rep_rem = check_program(&parse(bad_remove).expect("parse bad_remove"));
    assert!(!rep_rem.ok, "st.remove() inside phase(st) must fail closed");
    assert!(
        rep_rem.diagnostics.iter().any(|d| d.code == "E0862"),
        "expected E0862, got: {:?}",
        rep_rem.diagnostics
    );

    // 4. Negative control E0863: escaping store or its phase view via `return` or outer assignment
    let bad_escape_return = r#"
pub record MiniStore { items List[Int] }

impl MiniStore {
    pub pure fn values(self) List[Int] { self.items }
}

pub fn bad_return_view() List[Int] {
    let st = MiniStore { items = [1, 2, 3] }
    phase(st) {
        let view = st.values()
        return view
    }
    []
}
"#;
    let rep_esc1 = check_program(&parse(bad_escape_return).expect("parse bad_escape_return"));
    assert!(!rep_esc1.ok, "returning phase view must fail closed");
    assert!(
        rep_esc1.diagnostics.iter().any(|d| d.code == "E0863"),
        "expected E0863, got: {:?}",
        rep_esc1.diagnostics
    );

    let bad_escape_assign = r#"
pub record MiniStore { items List[Int] }

impl MiniStore {
    pub pure fn values(self) List[Int] { self.items }
}

pub fn bad_assign_outer_view() Int {
    let st = MiniStore { items = [1, 2, 3] }
    var leaked List[Int] = []
    phase(st) {
        leaked = st.values()
    }
    len(leaked)
}
"#;
    let rep_esc2 = check_program(&parse(bad_escape_assign).expect("parse bad_escape_assign"));
    assert!(!rep_esc2.ok, "assigning phase view to outer var must fail closed");
    assert!(
        rep_esc2.diagnostics.iter().any(|d| d.code == "E0863"),
        "expected E0863, got: {:?}",
        rep_esc2.diagnostics
    );
}
