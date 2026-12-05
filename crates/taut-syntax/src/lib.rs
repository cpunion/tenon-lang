pub mod ast;
pub mod cache;
pub mod comptime;
pub mod derive;
pub mod fmt;
pub mod layout;
pub mod graph_calls;
pub mod lexer;
pub mod literate;
pub mod parser;
pub mod project;
pub mod span;
pub mod virtual_std;

pub use ast::*;
pub use comptime::{ComptimeContext, eval_comptime_in_fn, expand_comptime_and_macros};
pub use derive::expand_derives;
pub use fmt::format_taut_source;
pub use layout::*;
pub use literate::{
    DocBlockMode, DocCodeBlock, extract_html_blocks, extract_literate_taut,
    extract_markdown_blocks, has_literate_directive, has_no_run_directive, is_html_path,
    is_literate_module_path, is_markdown_path,
};
pub use parser::{parse, parse_expr_str, parse_with_file_id, parse_with_recovery};
pub use project::{
    DepSpec, LoadMode, LockedPackage, PackageAuditReport, RegistryConfig, TautManifest,
    audit_package, build_git_auth_args, compare_semver, credentials_file_path,
    discover_test_packages, export_standalone_package_repo, find_enclosing_manifest,
    find_enclosing_workspace, format_dep_tree, generate_lockfile, hash_package_dir, http_request,
    http_request_with_auth, is_test_source_file, load_credentials, load_package,
    load_package_with_config, load_package_with_overlays, pack_package_json, remove_credential,
    resolve_auth_token, resolve_dep_dir, resolve_workspace_member_dirs, save_credential,
    semver_matches, sync_all_dependencies, sync_dependencies_with_options, sync_git_dependencies,
    taut_cache_root, unpack_package_json, vendor_dependencies, verify_lockfile,
};
pub use span::{ParseError, Span};

/// Single source of truth for core unprefixed language attributes that require no `import`.
/// ALL domain attributes (`@gpu.*`, `@mem.*`, `@ffi.*`, `@verify.*`, `@evolve.*`, `@lock.*`,
/// `@sync.*`, `@web.*`, `@db.*`, and user domains) MUST be imported via `import` (zero unimported fallback!).
pub fn is_builtin_attr_name(name: &str) -> bool {
    matches!(
        name,
        "test"
            | "ghost"
            | "bitfield"
            | "bits"
            | "must_use"
            | "linear"
            | "borrow"
            | "consume"
            | "derive"
            | "derive_impl"
            | "cfg"
            | "inline"
            | "cold"
            | "doc"
            | "redact"
            | "preemptible"
            | "rename"
            | "tag"
            | "skip_if_none"
            | "builtin_attr"
            | "comptime"
            | "comptime.check"
            | "__effects"
    )
}

use std::path::Path;

/// Evaluate `@cfg(...)` conditional compilation attributes and drop disabled items.
pub fn eval_cfg_attrs(program: &mut Program) {
    program.items.retain(|item| {
        let attrs: &[Attr] = match item {
            Item::TypeAlias(d) => &d.attrs,
            Item::Record(d) => &d.attrs,
            Item::Enum(d) => &d.attrs,
            Item::Interface(d) => &d.attrs,
            Item::Impl(d) => &d.attrs,
            Item::Fn(d) => &d.attrs,
            Item::ExternFn(d) => &d.attrs,
            Item::Bitfield(d) => &d.attrs,
            Item::Union(d) => &d.attrs,
            Item::Const(d) => &d.attrs,
            Item::Macro(d) => &d.attrs,
            Item::AttrDecl(d) => &d.attrs,
            Item::Import { .. }
            | Item::ComptimeBlock(_)
            | Item::MacroCall { .. } => return true,
        };
        attrs.iter().filter(|a| a.name == "cfg").all(eval_cfg_attr)
    });
}

fn eval_cfg_attr(attr: &Attr) -> bool {
    for arg in &attr.args {
        if let Some(k) = &arg.key {
            let val = match &arg.value.kind {
                ExprKind::Str(s) | ExprKind::Ident(s) => s.as_str(),
                ExprKind::Int(n) => {
                    if k == "target_pointer_width" {
                        if (*n as usize) != std::mem::size_of::<usize>() * 8 {
                            return false;
                        }
                        continue;
                    }
                    ""
                }
                _ => "",
            };
            match k.as_str() {
                "os" | "target_os" => {
                    if val != std::env::consts::OS {
                        return false;
                    }
                }
                "arch" | "target_arch" => {
                    if val != std::env::consts::ARCH {
                        return false;
                    }
                }
                "family" | "target_family" => {
                    if val != std::env::consts::FAMILY {
                        return false;
                    }
                }
                "target_pointer_width" => {
                    let expected = (std::mem::size_of::<usize>() * 8).to_string();
                    if val != expected {
                        return false;
                    }
                }
                _ => {}
            }
        } else if let ExprKind::Call { callee, args } = &arg.value.kind {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "not" && args.len() == 1 {
                    let inner_attr = Attr {
                        name: "cfg".into(),
                        source_name: None,
                        args: vec![AttrArg {
                            key: args[0].name.clone(),
                            value: args[0].value.clone(),
                        }],
                        span: attr.span,
                    };
                    if eval_cfg_attr(&inner_attr) {
                        return false;
                    }
                }
            }
        } else if let ExprKind::Ident(flag) = &arg.value.kind {
            match flag.as_str() {
                "unix" => {
                    if std::env::consts::FAMILY != "unix" {
                        return false;
                    }
                }
                "windows" => {
                    if std::env::consts::OS != "windows" {
                        return false;
                    }
                }
                "macos" => {
                    if std::env::consts::OS != "macos" {
                        return false;
                    }
                }
                "linux" => {
                    if std::env::consts::OS != "linux" {
                        return false;
                    }
                }
                "debug" => {
                    if !cfg!(debug_assertions) {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Load a `.taut` source file or package directory and recursively resolve all imports
/// (`import pkg.subpkg [as alias]`, `import pkg.subpkg.*`,
/// `import pkg.subpkg.{A, B as C}`), then evaluate `@cfg`, expand `comptime`/macros, and `@derive(...)`.
pub fn load_program_with_imports(entry: &Path) -> Result<Program, String> {
    load_package(entry, LoadMode::Production)
}

/// Load a `.taut` source file or package directory in test mode (including `*_test.taut` and `test fn`
/// for the root package while loading imported dependencies in production mode).
pub fn load_program_for_test(entry: &Path) -> Result<Program, String> {
    load_package(entry, LoadMode::Test)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn parses_date_and_refinements() {
        let src = r#"
pub type Amount = Int64 where self > 0
pub type Odd = Int64 where self % 2 != 0
pub type Even = Int64 where self % 2 == 0

pub pure fn is_leap_year(y Int) Bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

pub pure fn days_in_month(y Int, m Int where 1 <= self && self <= 12) Int
    ensures 28 <= result && result <= 31
{
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}

pub record Date {
    year  Int where 1 <= self && self <= 9999
    month Int where 1 <= self && self <= 12
    day   Int where 1 <= self && self <= days_in_month(year, month)
}
"#;
        let prog = parse(src).expect("should parse Date example");
        assert_eq!(prog.items.len(), 6);
    }

    #[test]
    fn parses_evolution_and_distributed_views() {
        let src = r#"
import std.evolve
import std.sync.topology as sync
@evolve.schema("billing.Order", storage = "orders")
pub record Order {
    @evolve.field(1) id Int64
    @evolve.field(2) amount Int64 where self > 0
}

@evolve.archive
pub record ZeroOrder {
    order_id Int64
    amount Int64 where self == 0
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order, retain = ["note"])
pub pure fn upgrade_order(old Order@v1) (Order@v2, Option[ZeroOrder]) {
    if old.amount == 0 {
        (Order@v2 { id = old.id, amount = 1 }, Some(ZeroOrder { order_id = old.id, amount = 0 }))
    } else {
        (Order@v2 { id = old.id, amount = old.amount }, None)
    }
}

pub pure fn downgrade_order(new Order@v2, arch Option[ZeroOrder]) Order@v1 {
    Order@v1 { id = new.id, amount = new.amount }
}

@sync.view("tasks.list", durability = "Reconstructible", max_items = 1000, max_payload = 16 MiB, max_frame = 4 MiB, journal_budget = 16 MiB, offline_recovery = "BoundedReset")
pub record TasksListView {
    task_id Text
}
"#;
        let prog = parse(src).expect("should parse @evolve.* and @sync.view");
        let user_items = prog
            .items
            .iter()
            .filter(|it| match it {
                Item::Record(r) => r.span.file_id == 0,
                Item::Fn(f) => f.span.file_id == 0,
                _ => false,
            })
            .count();
        assert_eq!(user_items, 5);
    }

    #[test]
    fn resolves_recursive_imports_utf8_and_loop_control() {
        let dir = std::env::temp_dir().join(format!("taut_import_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("mylib")).unwrap();
        fs::write(
            dir.join("mylib/base.taut"),
            "pub fn greet() Text { \"你好 Taut\" }\n",
        )
        .unwrap();
        fs::write(
            dir.join("mylib/helper.taut"),
            "import mylib.base\npub fn count_to(n Int) Int {\n  var i = 0\n  while i < n {\n    i += 1\n    if i == 2 { continue }\n    if i == 5 { break }\n  }\n  i\n}\n",
        )
        .unwrap();
        let entry = dir.join("app.taut");
        fs::write(
            &entry,
            "import mylib.helper\nimport mylib.base\npub fn main() Int { helper.count_to(10) }\n",
        )
        .unwrap();

        let prog = load_program_with_imports(&entry).expect("should load with imports");
        let _ = fs::remove_dir_all(&dir);
        // base.taut deduplicated: greet, count_to, main
        assert_eq!(prog.items.len(), 3);
        if let Item::Fn(f) = &prog.items[0] {
            assert_eq!(f.name, "greet");
            if let Some(tail) = &f.body.tail {
                assert_eq!(tail.kind, ExprKind::Str("你好 Taut".into()));
            } else {
                panic!("expected tail str");
            }
        } else {
            panic!("expected greet first");
        }
    }

    #[test]
    fn parses_systems_syntax_and_computes_exact_c_layouts() {
        let src = r#"
import std.ffi
pub const MAGIC UInt32 = 0xDEAD_BEEF

@ffi.repr(C)
pub record PacketHdr {
    ver  UInt8
    len  UInt32
    tag  UInt16
}

@ffi.packed
pub record PackedHdr {
    ver  UInt8
    len  UInt32
    tag  UInt16
}

@ffi.align(64)
pub record CacheAligned {
    val Int64
}

@ffi.repr(C)
pub union FloatBits {
    f Float32
    u UInt32
}

@bitfield(UInt16)
pub record TcpFlags {
    @bits(4) data_offset UInt16
    @bits(3) reserved    UInt16
    @bits(1) syn         UInt16
    @bits(1) ack         UInt16
}

@ffi.link("m")
extern "C" {
    fn sin(x Float64) Float64
    fn printf(fmt Ptr[UInt8], ...) Int32
}

@cfg(os = "nonexistent_os")
pub fn dropped_by_cfg() Int { 1 }

pub unsafe fn demo(p Ptr[UInt8]) Int {
    let arr [UInt8; 16] = [0; 16]
    defer { let _ = arr[0] }
    let x = (~0b1010) as UInt32
    let y = unsafe { sin(1.0) }
    0
}
"#;
        let prog = parse(src).expect("systems syntax should parse cleanly");
        assert!(!prog.items.iter().any(|i| matches!(i, Item::Fn(f) if f.name == "dropped_by_cfg")));
        let eng = LayoutEngine::from_program(&prog);
        let c_hdr = eng.struct_layout("PacketHdr").unwrap();
        assert_eq!(c_hdr.size, 12);
        assert_eq!(c_hdr.align, 4);
        assert_eq!(eng.offset_of("PacketHdr", "ver"), Some(0));
        assert_eq!(eng.offset_of("PacketHdr", "len"), Some(4));
        assert_eq!(eng.offset_of("PacketHdr", "tag"), Some(8));

        let p_hdr = eng.struct_layout("PackedHdr").unwrap();
        assert_eq!(p_hdr.size, 7);
        assert_eq!(p_hdr.align, 1);
        assert_eq!(eng.offset_of("PackedHdr", "len"), Some(1));
        assert_eq!(eng.offset_of("PackedHdr", "tag"), Some(5));

        let ca = eng.struct_layout("CacheAligned").unwrap();
        assert_eq!(ca.size, 64);
        assert_eq!(ca.align, 64);

        let ul = eng.union_layout("FloatBits").unwrap();
        assert_eq!(ul.size, 4);
        assert_eq!(ul.align, 4);

        let bf = eng.bitfield_layout("TcpFlags").unwrap();
        assert_eq!(bf.backing, ScalarKind::U16);
        assert_eq!(bf.total_bits, 9);
        assert_eq!(bf.fields[2].name, "syn");
        assert_eq!(bf.fields[2].bit_offset, 7);
        assert_eq!(bf.fields[2].mask, 1);
    }

    #[test]
    fn parses_and_expands_comptime_macros_and_reflection() {
        let src = r#"
pub record User {
    id   Int
    name Text
}

pub macro double_val(x) {
    (x + x)
}

comptime fn gen_const(name Text, val Int) Text {
    "pub const " ++ name ++ " Int = " ++ int_to_text(val)
}

gen_const!("MAGIC_NUM", 42)

comptime {
    "pub pure fn comptime_generated() Int { " ++ int_to_text(field_count[User]()) ++ " }"
}

pub attr route_get(path Text)

@route_get("/ping")
pub fn ping() Int { 200 }

pub fn main() Int {
    let a = comptime { 20 + 1 }
    let b = double_val!(a)
    let c = comptime if has_field[User]("name") { 1 } else { 0 }
    let r = comptime { len(fns_with_attr(attr_id(route_get))) }
    b + c + r + MAGIC_NUM + comptime_generated()
}
"#;
        let mut prog = parse(src).expect("comptime/macro syntax must parse");
        expand_comptime_and_macros(&mut prog).expect("comptime expansion must succeed");
        assert!(
            prog.items.iter().any(|i| matches!(i, Item::Const(c) if c.name == "MAGIC_NUM")),
            "typed generator macro must emit MAGIC_NUM const"
        );
        assert!(
            prog.items.iter().any(|i| matches!(i, Item::Fn(f) if f.name == "comptime_generated")),
            "top-level comptime block must emit comptime_generated fn"
        );
        assert!(
            !prog.items.iter().any(|i| matches!(i, Item::Fn(f) if f.is_comptime)),
            "comptime-only generator fns must be stripped after expansion"
        );
    }

    #[test]
    fn loads_directory_packages_and_discovers_tests() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("examples/modules_demo");
        let pkgs = discover_test_packages(&root).expect("discover_test_packages must succeed");
        // `mathlib/` has its own `taut.toml` (nested module boundary), so root discovers `app` and `util`
        assert_eq!(pkgs.len(), 2, "expected app & util packages under root boundary; got {:?}", pkgs);
        let nested_pkgs = discover_test_packages(&root.join("mathlib"))
            .expect("nested mathlib module discovery must succeed");
        assert_eq!(nested_pkgs.len(), 1, "expected mathlib package; got {:?}", nested_pkgs);

        let prod = load_package(&root.join("app"), LoadMode::Production)
            .expect("production load of modules_demo/app must succeed");
        assert!(
            !prod.items.iter().any(|i| matches!(i, Item::Fn(f) if f.is_test)),
            "production mode must strip inline test fns"
        );
        assert!(prod.items.iter().any(|i| matches!(i, Item::Fn(f) if f.name == "main")));

        let test_prog = load_package(&root.join("mathlib"), LoadMode::Test)
            .expect("test load of modules_demo/mathlib must succeed");
        assert!(!test_prog.test_file_ids.is_empty(), "mathlib_test.taut must be marked as test file");
        assert!(
            test_prog.items.iter().any(|i| matches!(i, Item::Fn(f) if f.is_test)),
            "test mode must load test fn items"
        );
    }

    #[test]
    fn converged_core_keywords_allow_former_domain_words_as_idents_and_reject_pruned_syntax() {
        // 1. All 28 former domain/contract/dead keywords work freely as ordinary variable & field names!
        let ok_src = r#"
pub record Metrics {
    stream        Int
    view          Int
    output        Int
    from          Int
    bounds        Int
    policy        Int
    archive       Int
    retain        Int
    allow_loss    Int
    bind          Int
    pacing        Int
    local_storage Int
    protocol      Int
    laws          Int
    lock_lattice  Int
    evolution     Int
    old           Int
    forall        Int
    requires      Int
    ensures       Int
    invariant     Int
    decreases     Int
    move          Int
    distinct      Int
    satisfies     Int
    fault_model   Int
    reactive      Int
    subscriber    Int
    test          Int
    bitfield      Int
    lemma         Int
}

pub pure fn use_names(old Int, output Int, view Int, stream Int, move Int, distinct Int, test Int, bitfield Int) Int
    requires old >= 0
    ensures result >= old(old)
{
    let policy = output + view
    let archive = stream + move + distinct
    let requires = 1
    let ensures = 2
    let invariant = 3
    let decreases = 4
    let lemma = test + bitfield
    old + policy + archive + requires + ensures + invariant + decreases + lemma
}
"#;
        let prog = parse(ok_src).expect("former domain/contract keywords must parse as ordinary idents");
        assert_eq!(prog.items.len(), 2);

        // 2. Removed redundant/dead & legacy DSL syntax must be rejected cleanly!
        for (label, bad_src) in [
            ("dead distinct keyword", "pub distinct type Id = Int\n"),
            ("dead move keyword", "pub fn f(x Int) Int { (move x) }\n"),
            ("dead T implements I infix", "pub fn f() Bool { (Int implements Eq) }\n"),
            ("dead quote decl alias", "pub macro m() { quote decl { pub fn f() Int { 1 } } }\n"),
            ("dead macro fat-arrow shorthand", "pub macro m(x) => x + 1\n"),
            ("dead inline record method", "pub record R { x Int\n fn get(self) Int { self.x } }\n"),
            ("dead record invariant clause", "pub record R { x Int\n invariant pos: x > 0 }\n"),
            ("dead non-range forall binder", "pub pure fn f(x Int) Bool { (forall y Int => y == x) }\n"),
            ("dead @axis block sugar", "pub record R { @axis(Intent) { x Int } }\n"),
            ("removed evolution DSL", "evolution Order: v1 <-> v2 { }\n"),
            ("removed protocol DSL", "pub protocol state_machine P { state { x Int = 0 } }\n"),
            ("removed lock_lattice DSL", "pub lock_lattice L { A < B }\n"),
            ("removed stream DSL", "pub stream S(id Text) Text { }\n"),
            ("removed reactive view DSL", "pub reactive view V(id Text) { }\n"),
            ("removed subscriber DSL", "pub subscriber Sub(id Text) { }\n"),
            ("removed lemma keyword", "lemma add_comm(a Int, b Int) ensures a + b == b + a {}\n"),
            ("removed bitfield keyword", "pub bitfield F : UInt16 { syn : 1 }\n"),
            ("removed test fn keyword", "test fn t() { assert true }\n"),
            ("removed bare ghost fn", "ghost pure fn g() Int { 0 }\n"),
            ("removed bare ghost field", "pub record R { ghost g Bool }\n"),
            ("legacy dotted pub attr decl", "pub attr my_domain.cmd(x Text)\n"),
        ] {
            assert!(
                parse(bad_src).is_err(),
                "removed syntax `{label}` must be rejected, but parsed cleanly:\n{bad_src}"
            );
        }
    }

    #[test]
    fn generic_comptime_reflection_layout_and_derive_impl_precedence() {
        let src = r#"
import std.ffi
import std.db.ddl as db

pub attr tag(label Text)
pub attr cmd(name Text, mode Text)

pub type Port = Int where self >= 1 && self <= 65535

@ffi.repr(C)
@tag("gpu_ubo")
@derive(Eq)
pub record Vec4Ubo {
    x Float32
    y Float32
    z Float32
    w Float32
}

@tag("entity")
pub record ServerCfg {
    @db.col("listen_port")
    port Port
    max_conns Int where self > 0
}

@cmd("ping", mode = "fast")
pub fn handle_ping(x Int) Int { x }

@derive_impl(Eq)
comptime fn custom_eq(info TypeInfo) Text {
    "impl Eq for " ++ info.name ++ " {\n    pub pure fn eq(self, other " ++ info.name ++ ") Bool { true }\n}\n"
}

comptime {
    comptime_assert(size_of[Vec4Ubo]() == 16, "Vec4Ubo must be 16 bytes")
    comptime_assert(align_of[Vec4Ubo]() == 4, "Vec4Ubo align must be 4")
    comptime_assert(offset_of(Vec4Ubo, "w") == 12, "w offset must be 12")
    comptime_assert(offset_of[Vec4Ubo]("z") == 8, "z offset must be 8")

    let cmds = fns_with_attr(attr_id(cmd))
    comptime_assert(len(cmds) == 1, "expected 1 cmd fn")
    comptime_assert(cmds[0].name == "handle_ping", "cmd fn name")
    comptime_assert(cmds[0].arg == "ping", "cmd arg0")
    comptime_assert(attr_named_arg(cmds[0], attr_id(cmd), "mode") == "fast", "named arg mode")

    let recs = records_with_attr(attr_id(tag))
    comptime_assert(len(recs) == 2, "expected 2 tag records")

    let cfg = type_info[ServerCfg]()
    comptime_assert(cfg.fields[0].base_ty == "Int", "Port base_ty must be Int")
    comptime_assert(contains(cfg.fields[0].refinement, "65535"), "Port refinement exposed")
    comptime_assert(attr_arg(cfg.fields[0], attr_id(db.col)) == "listen_port", "field attr_arg")
    comptime_assert(contains(cfg.fields[1].refinement, "self > 0"), "inline refinement exposed")
    ""
}
"#;
        let mut prog = parse(src).expect("generic reflection program must parse & expand");
        expand_derives(&mut prog);
        // Exactly ONE `impl Eq for Vec4Ubo` (from `@derive_impl(Eq)`), NOT duplicated by `derive.rs`!
        let eq_impls: Vec<_> = prog
            .items
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    Item::Impl(imp)
                        if imp.target_ty.display_name() == "Vec4Ubo"
                            && imp.interface.as_ref().is_some_and(|x| x.display_name() == "Eq")
                )
            })
            .collect();
        assert_eq!(eq_impls.len(), 1, "user @derive_impl(Eq) must override derive.rs without duplicate impl");
    }

    #[test]
    fn binary_package_bundle_private_git_auth_and_workspace_members() {
        // 1. Workspace member discovery on repo root `taut.toml`
        let ws_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..");
        let members = resolve_workspace_member_dirs(&ws_root)
            .expect("workspace member dirs must resolve cleanly");
        assert!(
            members.len() >= 4,
            "expected at least 4 ecosystem workspace members, got {:?}",
            members
        );

        // 2. Private Git HTTPS auth args (zero secret leak into URLs) vs SSH passthrough
        let bearer = build_git_auth_args("https://git.corp.internal/org/repo.git", Some("ghp_secret123"));
        assert_eq!(bearer, vec!["-c", "http.extraHeader=Authorization: Bearer ghp_secret123"]);
        let basic = build_git_auth_args("https://git.corp.internal/org/repo.git", Some("x-access-token:tok"));
        assert_eq!(basic.len(), 2);
        assert!(basic[1].starts_with("http.extraHeader=Authorization: Basic "));
        assert!(build_git_auth_args("git@git.corp.internal:org/repo.git", Some("tok")).is_empty());
        assert!(build_git_auth_args("https://git.corp.internal/org/repo.git", None).is_empty());

        // 3. Binary + UTF-8 package bundle round-trip + SHA-256 tamper rejection
        let tmp = std::env::temp_dir().join(format!("taut_bin_pkg_test_{}", std::process::id()));
        let src_dir = tmp.join("src_pkg");
        let dst_dir = tmp.join("dst_pkg");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(src_dir.join("assets")).unwrap();
        std::fs::write(
            src_dir.join("taut.toml"),
            "[package]\nname = \"binpkg\"\nversion = \"0.1.0\"\ninclude = [\"assets/blob.bin\"]\n",
        )
        .unwrap();
        std::fs::write(src_dir.join("lib.taut"), "pub pure fn id(x Int) Int { x }\n").unwrap();
        let raw_bin: Vec<u8> = vec![0x89, 0x50, 0x4E, 0x47, 0x00, 0xFF, 0xFE, 0x42, 0x13, 0x37];
        std::fs::write(src_dir.join("assets/blob.bin"), &raw_bin).unwrap();

        let (digest, bundle_json) = pack_package_json(&src_dir, "binpkg", "0.1.0")
            .expect("pack_package_json must encode binary assets via base64");
        assert!(bundle_json.contains("\"encoding\": \"base64\""));
        let unpacked_digest = unpack_package_json(bundle_json.as_bytes(), &dst_dir, Some(&digest))
            .expect("unpack_package_json must decode binary assets and verify SHA-256");
        assert_eq!(unpacked_digest, digest);
        assert_eq!(std::fs::read(dst_dir.join("assets/blob.bin")).unwrap(), raw_bin);

        // Tamper with expected digest -> MUST fail closed
        assert!(unpack_package_json(bundle_json.as_bytes(), &dst_dir, Some("0000000000000000")).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn structured_quote_splicing_and_pure_taut_generic_enum_and_json_derives() {
        // 1. Structured `quote expr` & `quote items` with `unquote`, `unquote_ident`,
        //    `unquote_field`, `type_of`, `comptime for`, and `++` item concatenation!
        let quote_src = r#"
pub record Point {
    x Int
    y Int
}

comptime fn gen_accessor(info TypeInfo) QuoteItems {
    let T = type_of(info.name)
    let f0 = info.fields[0].name
    let f1 = info.fields[1].name
    let sum_e = quote expr { unquote_field(p, f0) + unquote_field(p, f1) }
    let items_a = quote items {
        pub pure fn point_sum(p T) Int {
            unquote(sum_e)
        }
    }
    let items_b = quote items {
        pub pure fn point_field_count() Int {
            var n = 0
            comptime for f in info.fields {
                n = n + 1
            }
            n
        }
    }
    items_a ++ items_b
}

comptime {
    gen_accessor(type_info[Point]())
}
"#;
        let qprog = parse(quote_src).expect("structured quote splicing must parse & expand");
        let fn_names: Vec<_> = qprog
            .items
            .iter()
            .filter_map(|it| match it {
                Item::Fn(f) => Some(f.name.as_str()),
                _ => None,
            })
            .collect();
        assert!(fn_names.contains(&"point_sum"), "expected point_sum in {:?}", fn_names);
        assert!(fn_names.contains(&"point_field_count"), "expected point_field_count in {:?}", fn_names);

        // 2. Pure-Taut `@derive(Eq, Hash, Display)` on generic Record + Enum via std/core/ops.taut
        //    AND `@derive(ToJson, FromJson, JsonSchema)` on Record + Enum via std/encoding/json.taut!
        let tmp = std::env::temp_dir().join(format!("taut_pure_derive_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let entry = tmp.join("main.taut");
        std::fs::write(
            &entry,
            r#"import std.core.ops
import std.core.types.{Positive}
import std.encoding.json

@derive(Eq, Hash, Display)
pub record Pair[A, B] {
    first A
    second B
}

@derive(Eq, Hash, Display, ToJson, FromJson)
@tag("kind")
pub enum Shape {
    Empty
    Circle(Int)
}

@derive(ToJson, FromJson, JsonSchema)
pub record Config {
    @rename("max_retries")
    @doc("Retry cap")
    retries Positive
    @skip_if_none
    label Option[Text]
}
"#,
        )
        .unwrap();
        let loaded = load_package(&entry, LoadMode::Production).expect("pure-Taut derives must load cleanly");
        let has_impl = |target_prefix: &str, iface: &str| {
            loaded.items.iter().any(|it| match it {
                Item::Impl(imp) => {
                    imp.target_ty.display_name().starts_with(target_prefix)
                        && imp.interface.as_ref().is_some_and(|i| i.display_name() == iface)
                }
                _ => false,
            })
        };
        assert!(has_impl("Pair[A, B]", "Eq"));
        assert!(has_impl("Pair[A, B]", "Hash"));
        assert!(has_impl("Pair[A, B]", "Display"));
        assert!(has_impl("Shape", "Eq"));
        assert!(has_impl("Shape", "Hash"));
        assert!(has_impl("Shape", "Display"));
        assert!(has_impl("Shape", "ToJson"));
        assert!(has_impl("Shape", "FromJson"));
        assert!(has_impl("Config", "ToJson"));
        assert!(has_impl("Config", "FromJson"));
        assert!(has_impl("Config", "JsonSchema"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn package_audit_passes_workspace_and_rejects_leaked_git_secret_or_missing_asset() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let members = resolve_workspace_member_dirs(repo_root).expect("workspace members");
        assert!(members.len() >= 4, "expected all 4 ecosystem packages");
        for m in &members {
            let report = audit_package(m).expect("workspace package audit");
            assert!(
                report.ok && report.errors.is_empty(),
                "workspace package `{}` failed audit: {:?}",
                report.package,
                report.errors
            );
        }

        let tmp = std::env::temp_dir().join(format!(
            "taut_audit_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("taut.toml"),
            r#"[package]
name = "leaky_pkg"
version = "0.1.0"
include = ["missing_native.c"]

[registries.corp]
url = "https://bot:ghp_supersecret123@registry.example.com"

[dependencies.priv_dep]
git = "https://oauth2:glpat-secret999@gitlab.example.com/team/priv.git"
"#,
        )
        .unwrap();
        std::fs::write(tmp.join("lib.taut"), "pub fn ok() Int { 1 }\n").unwrap();
        std::fs::write(tmp.join("taut.lock"), "version = 1\n# tampered\n").unwrap();

        let bad = audit_package(&tmp).expect("audit report");
        assert!(!bad.ok, "expected audit failure on secret/asset/lockfile violations");
        assert!(bad.errors.iter().any(|e| e.contains("missing_native.c")));
        assert!(bad.errors.iter().any(|e| e.contains("[registries.corp].url")));
        assert!(bad.errors.iter().any(|e| e.contains("priv_dep")));
        assert!(bad.errors.iter().any(|e| e.contains("taut.lock")));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn split_repo_export_bundles_all_workspace_packages_with_native_shims_and_lockfiles() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let members = resolve_workspace_member_dirs(repo_root).expect("workspace members");
        let tmp = std::env::temp_dir().join(format!(
            "taut_split_export_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        for m in &members {
            let folder = m.file_name().unwrap();
            let dst = tmp.join(folder);
            let (pkg_name, locked, digest) =
                export_standalone_package_repo(m, &dst).expect("standalone export must succeed");
            assert!(!pkg_name.is_empty() && locked >= 1 && digest.len() == 64);
            assert!(dst.join("taut.toml").is_file());
            assert!(dst.join("taut.lock").is_file());
            let lock_txt = std::fs::read_to_string(dst.join("taut.lock")).unwrap();
            assert!(
                lock_txt.contains("source = \"path:.\""),
                "exported taut.lock must use portable `path:.` root source, got:\n{}",
                lock_txt
            );
            let relocated = tmp.join(format!("{}_relocated", folder.to_string_lossy()));
            std::fs::rename(&dst, &relocated).unwrap();
            assert!(
                verify_lockfile(&relocated).is_ok(),
                "exported taut.lock must verify after relocating directory"
            );
            std::fs::rename(&relocated, &dst).unwrap();
            if pkg_name == "taut_desktop" {
                assert!(dst.join("webview_linux.c").is_file());
                assert!(dst.join("webview_windows.c").is_file());
                assert!(dst.join("webview_macos.m").is_file());
            }
            if pkg_name == "taut_ai" {
                assert!(dst.join("nccl_shim.c").is_file());
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn literate_markdown_loads_directly_and_supports_taut_md_module_imports() {
        let tmp = std::env::temp_dir().join(format!(
            "taut_literate_import_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Importable `.taut.md` literate module
        let lib_md = tmp.join("calc.taut.md");
        std::fs::write(
            &lib_md,
            "# Calc Library\n\nProse before code.\n\n```taut\npub pure fn triple(x Int) Int { x * 3 }\n```\n",
        )
        .unwrap();

        // 2. Executable `.md` file importing the `.taut.md` module (with non-Taut & compile_fail fences ignored!)
        let app_md = tmp.join("guide.md");
        std::fs::write(
            &app_md,
            "# Guide\n\n```bash\necho hello\n```\n\n```taut\nimport calc\npub fn main() Int { calc.triple(14) }\n```\n\n```taut,compile_fail\nthis is not valid syntax @@@\n```\n",
        )
        .unwrap();

        let prog = load_program_with_imports(&app_md).expect("literate .md importing .taut.md must load");
        let fns: Vec<(&str, usize)> = prog
            .items
            .iter()
            .filter_map(|it| match it {
                Item::Fn(f) => Some((f.name.as_str(), f.span.line)),
                _ => None,
            })
            .collect();
        // Exact 1-to-1 line preservation: `triple` is on line 6 of calc.taut.md, `main` is on line 9 of guide.md!
        assert!(fns.contains(&("triple", 6)), "expected triple at line 6, got {:?}", fns);
        assert!(fns.contains(&("main", 9)), "expected main at line 9, got {:?}", fns);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn balanced_concat_avoids_debug_stack_overflow() {
        fn expr_depth(e: &Expr) -> usize {
            match &e.kind {
                ExprKind::Binary { left, right, .. } => 1 + expr_depth(left).max(expr_depth(right)),
                _ => 1,
            }
        }

        // 2,000 chained `++` terms would overflow debug Drop stack if left-leaning;
        // balanced folding bounds AST depth to O(log N).
        let mut src = String::from("pub pure fn big() Text {\n    \"s0\"");
        for i in 1..2000 {
            src.push_str(&format!(" ++ \"s{i}\""));
        }
        src.push_str("\n}\n");
        let prog = parse(&src).expect("2000-term concat chain should parse");
        if let Item::Fn(f) = &prog.items[0] {
            let tail = f.body.tail.as_ref().expect("tail expr");
            let depth = expr_depth(tail);
            assert!(
                depth <= 16,
                "expected O(log N) balanced concat depth <= 16, got {depth}"
            );
        } else {
            panic!("expected fn item");
        }
        drop(prog);

        // Also parse & drop the real 515-term std/nn/gpu/transformer_tpu.taut in debug mode!
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let tpu_path = repo_root.join("std/nn/gpu/transformer_tpu.taut");
        if tpu_path.exists() {
            let tpu_src = std::fs::read_to_string(&tpu_path).unwrap();
            let tpu_prog = parse(&tpu_src).expect("transformer_tpu.taut should parse cleanly");
            assert!(!tpu_prog.items.is_empty());
            drop(tpu_prog);
        }
    }
}
