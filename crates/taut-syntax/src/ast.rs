use crate::span::Span;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Per-file module visibility metadata recorded by `project.rs` when loading multi-file programs.
/// Enforces default-qualified dotted imports (`import std.core.types` -> `types.xxx`) unless
/// explicitly brought into unqualified scope via `import mod.*` or `import mod.{a, b}`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FileVisibility {
    /// Package ID owning this file (same-package items are always visible unqualified).
    pub own_pkg_id: u32,
    /// Package IDs imported via wildcard `import pkg.*`.
    pub glob_pkgs: Vec<u32>,
    /// Explicitly imported unqualified symbol names (`import pkg.{a, b}` or `import pkg.a`)
    /// mapping canonical symbol name -> allowed defining package IDs (supports complementary overloads).
    pub direct_items: BTreeMap<String, Vec<u32>>,
    /// Spans `(start, end)` inside this file resolved from an explicit qualified namespace access
    /// (e.g. `types.Positive`, `math.min`, `nn.Linear`) -> allowed defining package IDs.
    pub qualified_spans: BTreeMap<(usize, usize), Vec<u32>>,
    /// Imported module namespaces in this file (`ns_alias -> (included_pkg_ids, import_path)`)
    /// for actionable `E0108`/`E0106` diagnostics.
    pub imported_namespaces: BTreeMap<String, (Vec<u32>, String)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub items: Vec<Item>,
    #[serde(default)]
    pub source_files: Vec<String>,
    /// Maps `file_id` (index into `source_files`) -> `package_id`.
    /// Files within the same directory package share the same `package_id`.
    #[serde(default)]
    pub file_packages: Vec<u32>,
    /// File IDs that came from `*_test.taut` files (production files may never depend on them).
    #[serde(default)]
    pub test_file_ids: Vec<u32>,
    /// Per-file strict import visibility table indexed by `file_id` (empty for single-file parses).
    #[serde(default)]
    pub file_visibility: Vec<FileVisibility>,
    /// `[configuration]` key-value map from `taut.toml` for compile-time queries.
    #[serde(default)]
    pub build_config: BTreeMap<String, String>,
    /// Preserved compile-time-only items (`macro`, `comptime fn`) after expansion for IDE/LSP navigation.
    #[serde(default)]
    pub comptime_items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportNamed {
    pub name: String,
    #[serde(default)]
    pub alias: Option<String>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ImportKind {
    /// Legacy string path: `import "std/text/text.taut" [as t]`
    FilePath(String),
    /// Go-style dotted import: `import pkg.subpkg [as alias]` (or item import `import pkg.subpkg.Item`)
    Package(Vec<String>),
    /// Wildcard import: `import pkg.subpkg.*`
    Glob(Vec<String>),
    /// Selective import: `import pkg.subpkg.{Type1, Type2 as T2, fn1}`
    Selective {
        segments: Vec<String>,
        names: Vec<ImportNamed>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MacroDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub params: Vec<String>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttrDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attr {
    pub name: String,
    pub args: Vec<AttrArg>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttrArg {
    pub key: Option<String>,
    pub value: Expr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Item {
    Import {
        path: String,
        #[serde(default)]
        alias: Option<String>,
        #[serde(default)]
        kind: Option<ImportKind>,
        span: Span,
    },
    Macro(MacroDecl),
    AttrDecl(AttrDecl),
    ComptimeBlock(Block),
    MacroCall {
        name: String,
        args: Vec<Expr>,
        span: Span,
    },
    TypeAlias(TypeAliasDecl),
    Record(RecordDecl),
    Enum(EnumDecl),
    Interface(InterfaceDecl),
    Impl(ImplDecl),
    Fn(FnDecl),
    ExternFn(ExternFnDecl),
    Bitfield(BitfieldDecl),
    Union(UnionDecl),
    Const(ConstDecl),
    Evolution(EvolutionDecl),
    LockLattice(LockLatticeDecl),
    Protocol(ProtocolDecl),
    Stream(StreamDecl),
    View(ViewDecl),
    Subscriber(SubscriberDecl),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterfaceDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub type_params: Vec<String>,
    #[serde(default)]
    pub type_param_bounds: BTreeMap<String, Vec<String>>,
    pub assoc_types: Vec<String>,
    pub methods: Vec<InterfaceMethodDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterfaceMethodDecl {
    pub attrs: Vec<Attr>,
    pub is_pure: bool,
    pub is_async: bool,
    pub name: String,
    pub type_params: Vec<String>,
    #[serde(default)]
    pub type_param_bounds: BTreeMap<String, Vec<String>>,
    pub params: Vec<ParamDecl>,
    pub ret_ty: Option<TypeExpr>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub default_body: Option<Block>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImplDecl {
    pub attrs: Vec<Attr>,
    pub type_params: Vec<String>,
    #[serde(default)]
    pub type_param_bounds: BTreeMap<String, Vec<String>>,
    /// `None` for inherent `impl Target { ... }`, `Some(Iface)` for `impl Iface for Target { ... }`.
    pub interface: Option<TypeExpr>,
    pub target_ty: TypeExpr,
    pub assoc_bindings: Vec<(String, TypeExpr)>,
    pub methods: Vec<FnDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypeAliasDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub type_params: Vec<String>,
    #[serde(default)]
    pub type_param_bounds: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub type_param_defaults: BTreeMap<String, TypeExpr>,
    #[serde(default)]
    pub variadic_param: Option<String>,
    pub base: TypeExpr,
    pub predicate: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub type_params: Vec<String>,
    #[serde(default)]
    pub type_param_bounds: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub type_param_defaults: BTreeMap<String, TypeExpr>,
    pub fields: Vec<FieldDecl>,
    pub where_clauses: Vec<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldDecl {
    pub attrs: Vec<Attr>,
    #[serde(default)]
    pub is_ghost: bool,
    pub name: String,
    pub ty: TypeExpr,
    pub predicate: Option<Expr>,
    pub default: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnumDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub type_params: Vec<String>,
    #[serde(default)]
    pub type_param_bounds: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub type_param_defaults: BTreeMap<String, TypeExpr>,
    pub variants: Vec<VariantDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantDecl {
    pub name: String,
    pub fields: Vec<FieldDecl>,
    pub predicate: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FnDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub is_pure: bool,
    pub is_async: bool,
    pub is_test: bool,
    #[serde(default)]
    pub is_unsafe: bool,
    #[serde(default)]
    pub is_comptime: bool,
    #[serde(default)]
    pub is_ghost: bool,
    pub name: String,
    pub type_params: Vec<String>,
    #[serde(default)]
    pub type_param_bounds: BTreeMap<String, Vec<String>>,
    pub params: Vec<ParamDecl>,
    pub ret_ty: Option<TypeExpr>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub body: Block,
    pub span: Span,
}

impl FnDecl {
    /// Returns effect polymorphism parameter names declared via `[..., effect E]` (ADR-0001 D04).
    pub fn effect_params(&self) -> Vec<String> {
        self.type_param_bounds
            .iter()
            .filter_map(|(k, bs)| {
                if bs.iter().any(|b| b == "__effect__") {
                    Some(k.clone())
                } else {
                    None
                }
            })
            .collect()
    }

    /// Returns declared effect names from trailing `/ E, io, async` clause on the function signature.
    pub fn declared_effects(&self) -> Vec<String> {
        let mut out = Vec::new();
        for a in &self.attrs {
            if a.name == "__effects" {
                for arg in &a.args {
                    if let ExprKind::Str(s) | ExprKind::Ident(s) = &arg.value.kind {
                        out.push(s.clone());
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternFnDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub abi: String,
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub ret_ty: Option<TypeExpr>,
    #[serde(default)]
    pub is_variadic: bool,
    pub link_lib: Option<String>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BitfieldFieldDecl {
    pub name: String,
    pub bits: u32,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BitfieldDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub backing_ty: TypeExpr,
    pub fields: Vec<BitfieldFieldDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnionDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub ty: TypeExpr,
    pub value: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamDecl {
    pub is_inout: bool,
    pub is_comptime: bool,
    #[serde(default)]
    pub is_variadic: bool,
    pub name: String,
    pub ty: TypeExpr,
    pub predicate: Option<Expr>,
    #[serde(default)]
    pub default: Option<Expr>,
    pub span: Span,
}

impl ParamDecl {
    /// Inside a function body/contract and after variadic lowering, `...xs T` has type `List[T]`.
    pub fn effective_type(&self) -> TypeExpr {
        if self.is_variadic {
            TypeExpr::Named {
                name: "List".into(),
                version: None,
                args: vec![self.ty.clone()],
                span: self.span,
            }
        } else {
            self.ty.clone()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvolutionFieldPolicy {
    /// Lens method the clause is attached to (`"up"`, `"down"`, `"reup"`).
    pub method: String,
    /// Optional receiver parameter identifier in `allow_loss(recv.field)` / `retain(recv.field)`.
    pub receiver: Option<String>,
    /// Dotted field/tuple-index path written in the clause (e.g. `"note"`, `"line.note"`, `"pair.2"`).
    pub field: String,
    /// Path segments after the optional receiver (e.g. `["line", "note"]` or `["pair", "2"]`).
    #[serde(default)]
    pub path: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvolutionDecl {
    pub attrs: Vec<Attr>,
    pub entity: String,
    pub from_ver: String,
    pub to_ver: String,
    pub policy: Vec<(String, Expr)>,
    pub archives: Vec<RecordDecl>,
    pub up: Option<FnDecl>,
    pub down: Option<FnDecl>,
    pub retain_fields: Vec<String>,
    pub allow_loss_fields: Vec<String>,
    #[serde(default)]
    pub retain_policies: Vec<EvolutionFieldPolicy>,
    #[serde(default)]
    pub allow_loss_policies: Vec<EvolutionFieldPolicy>,
    pub reup: Option<FnDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LockLatticeDecl {
    pub is_pub: bool,
    pub name: String,
    pub levels: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolVarDecl {
    #[serde(default)]
    pub is_ghost: bool,
    pub name: String,
    pub ty: TypeExpr,
    pub init: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolActionDecl {
    #[serde(default)]
    pub attrs: Vec<Attr>,
    pub name: String,
    pub is_fault: bool,
    #[serde(default)]
    pub expected_invariant: Option<String>,
    pub guard: Option<Expr>,
    pub updates: Vec<(String, Expr)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub kind: Option<String>,
    pub name: String,
    pub type_params: Vec<String>,
    pub state_vars: Vec<ProtocolVarDecl>,
    pub actions: Vec<ProtocolActionDecl>,
    pub fault_actions: Vec<ProtocolActionDecl>,
    pub invariants: Vec<NamedExpr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub item_ty: TypeExpr,
    pub entries: Vec<(String, Expr)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub is_reactive: bool,
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub source: Option<String>,
    pub properties: Vec<(String, Expr)>,
    pub bounds: Vec<(String, Expr)>,
    pub body: Option<Block>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubscriberDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub view_name: Option<String>,
    pub pacing: Vec<(String, Expr)>,
    pub storage: Vec<(String, Expr)>,
    pub properties: Vec<(String, Expr)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedExpr {
    pub name: String,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TypeExpr {
    Named {
        name: String,
        version: Option<String>,
        args: Vec<TypeExpr>,
        span: Span,
    },
    Dyn {
        interface: String,
        args: Vec<TypeExpr>,
        span: Span,
    },
    Tuple(Vec<TypeExpr>, Span),
    Fn {
        params: Vec<TypeExpr>,
        ret: Option<Box<TypeExpr>>,
        span: Span,
    },
    Array {
        elem: Box<TypeExpr>,
        len: usize,
        span: Span,
    },
}

impl TypeExpr {
    /// Constructs a keyword-named type argument (e.g. `DType = Float16` in `Matrix[4, 8, DType = Float16]`).
    pub fn named_arg(key: String, value: TypeExpr, span: Span) -> Self {
        TypeExpr::Named {
            name: format!("__named__:{}", key),
            version: None,
            args: vec![value],
            span,
        }
    }

    /// Extracts `(key, value)` if this `TypeExpr` is a keyword-named type argument (`DType = Float16`).
    pub fn as_named_arg(&self) -> Option<(&str, &TypeExpr)> {
        if let TypeExpr::Named { name, args, .. } = self {
            if let Some(key) = name.strip_prefix("__named__:") {
                if args.len() == 1 {
                    return Some((key, &args[0]));
                }
            }
        }
        None
    }

    pub fn display_name(&self) -> String {
        if let Some((k, v)) = self.as_named_arg() {
            return format!("{} = {}", k, v.display_name());
        }
        match self {
            TypeExpr::Named {
                name,
                version,
                args,
                ..
            } => {
                let mut out = name.clone();
                if let Some(v) = version {
                    out.push('@');
                    out.push_str(v);
                }
                if !args.is_empty() {
                    out.push('[');
                    for (i, a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&a.display_name());
                    }
                    out.push(']');
                }
                out
            }
            TypeExpr::Dyn {
                interface, args, ..
            } => {
                let mut out = format!("dyn {}", interface);
                if !args.is_empty() {
                    out.push('[');
                    for (i, a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&a.display_name());
                    }
                    out.push(']');
                }
                out
            }
            TypeExpr::Tuple(elems, _) => {
                let parts: Vec<_> = elems.iter().map(|e| e.display_name()).collect();
                format!("({})", parts.join(", "))
            }
            TypeExpr::Fn { params, ret, .. } => {
                let parts: Vec<_> = params.iter().map(|e| e.display_name()).collect();
                match ret {
                    Some(r) => format!("fn({}) {}", parts.join(", "), r.display_name()),
                    None => format!("fn({})", parts.join(", ")),
                }
            }
            TypeExpr::Array { elem, len, .. } => {
                format!("Array[{}, {}]", elem.display_name(), len)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ForBinding {
    Ident(String),
    Tuple(Vec<String>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LambdaParam {
    pub name: String,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Stmt {
    Let {
        name: String,
        ty: Option<TypeExpr>,
        value: Expr,
        is_mut: bool,
        span: Span,
    },
    LetTuple {
        names: Vec<String>,
        ty: Option<TypeExpr>,
        value: Expr,
        is_mut: bool,
        span: Span,
    },
    Assign {
        target: Expr,
        op: AssignOp,
        value: Expr,
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
    Assert {
        cond: Expr,
        span: Span,
    },
    Mutate {
        target: String,
        body: Block,
        span: Span,
    },
    While {
        cond: Expr,
        invariants: Vec<Expr>,
        decreases: Option<Expr>,
        body: Block,
        span: Span,
    },
    For {
        binding: ForBinding,
        iter: Expr,
        body: Block,
        span: Span,
    },
    Break {
        span: Span,
    },
    Continue {
        span: Span,
    },
    Defer {
        body: Block,
        span: Span,
    },
    Ghost {
        body: Block,
        span: Span,
    },
    Expr {
        expr: Expr,
        #[serde(default)]
        is_discard: bool,
        span: Span,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssignOp {
    Set,
    AddSet,
    SubSet,
    MulSet,
    DivSet,
    BitAndSet,
    BitOrSet,
    BitXorSet,
    ShlSet,
    ShrSet,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Ident(String),
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Unary {
        op: UnOp,
        expr: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<CallArg>,
    },
    GenericInst {
        expr: Box<Expr>,
        type_args: Vec<TypeExpr>,
    },
    Field {
        target: Box<Expr>,
        field: String,
    },
    TupleIndex {
        target: Box<Expr>,
        index: usize,
    },
    Index {
        target: Box<Expr>,
        index: Box<Expr>,
    },
    Try(Box<Expr>),
    Range {
        start: Box<Expr>,
        end: Box<Expr>,
    },
    Lambda {
        params: Vec<LambdaParam>,
        ret_ty: Option<TypeExpr>,
        body: Box<Expr>,
    },
    RecordLit {
        name: String,
        version: Option<String>,
        fields: Vec<(String, Expr)>,
    },
    Tuple(Vec<Expr>),
    List(Vec<Expr>),
    ArrayRepeat {
        value: Box<Expr>,
        len: usize,
    },
    Cast {
        expr: Box<Expr>,
        ty: TypeExpr,
    },
    TryCast {
        expr: Box<Expr>,
        ty: TypeExpr,
    },
    Unsafe(Block),
    Comptime(Block),
    ComptimeIf {
        cond: Box<Expr>,
        then_block: Block,
        else_branch: Option<Box<Expr>>,
    },
    ComptimeFor {
        binding: String,
        iter: Box<Expr>,
        body: Block,
    },
    MacroCall {
        name: String,
        args: Vec<Expr>,
    },
    /// Hygienic quoted expression fragment: `quote expr { ... }` (ADR-0004).
    QuoteExpr(Block),
    /// Hygienic quoted declaration/item fragment: `quote items { ... }` (ADR-0004).
    QuoteItems(Vec<Item>),
    If {
        cond: Box<Expr>,
        then_block: Block,
        else_branch: Option<Box<Expr>>,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    Block(Block),
    Await(Box<Expr>),
    Old(Box<Expr>),
    Quantifier {
        is_forall: bool,
        var: String,
        lo: Box<Expr>,
        hi: Box<Expr>,
        body: Box<Expr>,
    },
    UnitValue {
        value: i64,
        unit: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallArg {
    pub name: Option<String>,
    pub value: Expr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchArm {
    pub patterns: Vec<Pattern>,
    pub guard: Option<Expr>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Pattern {
    Wildcard(Span),
    Int(i64, Span),
    Bool(bool, Span),
    Str(String, Span),
    Ident(String, Span),
    Variant {
        name: String,
        binding: Option<String>,
        span: Span,
    },
    VariantMulti {
        name: String,
        patterns: Vec<Pattern>,
        span: Span,
    },
    Tuple(Vec<Pattern>, Span),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinOp {
    Or,
    And,
    Implies,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    MatMul,
    Concat,
    BitOr,
    BitXor,
    BitAnd,
    Shl,
    Shr,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Or => "||",
            BinOp::And => "&&",
            BinOp::Implies => "=>",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Mod => "%",
            BinOp::MatMul => "@",
            BinOp::Concat => "++",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::BitAnd => "&",
            BinOp::Shl => "<<",
            BinOp::Shr => ">>",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnOp {
    Neg,
    Not,
    BitNot,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedCallArg {
    pub arg: CallArg,
    pub is_default: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CallArgError {
    PositionalAfterNamed {
        span: Span,
    },
    UnknownNamed {
        name: String,
        span: Span,
    },
    DuplicateArg {
        name: String,
        span: Span,
    },
    TooManyPositional {
        expected_min: usize,
        expected_max: usize,
        found: usize,
        span: Span,
    },
    MissingRequired {
        missing: Vec<String>,
        expected_min: usize,
        expected_max: usize,
        found: usize,
        span: Span,
    },
}

/// Canonicalizes positional, keyword-named (`seed = 71`), default (`seed Int = 42`),
/// and variadic (`...rest T`, packed into `ExprKind::List(...)`) call arguments into
/// parameter declaration order.
pub fn resolve_call_args(
    params: &[ParamDecl],
    args: &[CallArg],
    call_span: Span,
) -> Result<Vec<ResolvedCallArg>, Vec<CallArgError>> {
    let has_variadic = params.last().is_some_and(|p| p.is_variadic);
    let fixed_count = if has_variadic {
        params.len() - 1
    } else {
        params.len()
    };
    let mut slots: Vec<Option<ResolvedCallArg>> = vec![None; params.len()];
    let mut var_items: Vec<Expr> = Vec::new();
    let mut errors: Vec<CallArgError> = Vec::new();
    let mut seen_named = false;
    let mut next_pos = 0usize;

    for a in args {
        if let Some(ref k) = a.name {
            seen_named = true;
            if let Some(idx) = params[..fixed_count].iter().position(|p| p.name == *k) {
                if slots[idx].is_some() {
                    errors.push(CallArgError::DuplicateArg {
                        name: k.clone(),
                        span: a.value.span,
                    });
                } else {
                    slots[idx] = Some(ResolvedCallArg {
                        arg: CallArg {
                            name: None,
                            value: a.value.clone(),
                        },
                        is_default: false,
                    });
                }
            } else {
                errors.push(CallArgError::UnknownNamed {
                    name: k.clone(),
                    span: a.value.span,
                });
            }
        } else if seen_named {
            errors.push(CallArgError::PositionalAfterNamed { span: a.value.span });
        } else if next_pos < fixed_count {
            slots[next_pos] = Some(ResolvedCallArg {
                arg: CallArg {
                    name: None,
                    value: a.value.clone(),
                },
                is_default: false,
            });
            next_pos += 1;
        } else if has_variadic {
            var_items.push(a.value.clone());
        } else {
            next_pos += 1;
        }
    }

    let expected_min = params[..fixed_count]
        .iter()
        .filter(|p| p.default.is_none())
        .count();
    if !has_variadic && next_pos > params.len() {
        errors.push(CallArgError::TooManyPositional {
            expected_min,
            expected_max: params.len(),
            found: args.len(),
            span: call_span,
        });
    }

    if has_variadic {
        let pack_span = var_items
            .first()
            .zip(var_items.last())
            .map(|(a, b)| a.span.merge(b.span))
            .unwrap_or(call_span);
        slots[fixed_count] = Some(ResolvedCallArg {
            arg: CallArg {
                name: None,
                value: Expr {
                    kind: ExprKind::List(var_items),
                    span: pack_span,
                },
            },
            is_default: false,
        });
    }

    let mut missing = Vec::new();
    for (idx, p) in params[..fixed_count].iter().enumerate() {
        if slots[idx].is_none() {
            if let Some(ref def) = p.default {
                slots[idx] = Some(ResolvedCallArg {
                    arg: CallArg {
                        name: None,
                        value: def.clone(),
                    },
                    is_default: true,
                });
            } else {
                missing.push(p.name.clone());
            }
        }
    }

    if !missing.is_empty() {
        errors.push(CallArgError::MissingRequired {
            missing,
            expected_min,
            expected_max: if has_variadic { usize::MAX } else { params.len() },
            found: args.len(),
            span: call_span,
        });
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    Ok(slots.into_iter().map(|s| s.unwrap()).collect())
}

/// Best-effort canonicalization for type inference / error recovery: places positional and
/// matching named arguments into parameter order, packs variadic args, and fills available defaults.
pub fn resolve_call_args_best_effort(
    params: &[ParamDecl],
    args: &[CallArg],
) -> Vec<Option<ResolvedCallArg>> {
    let has_variadic = params.last().is_some_and(|p| p.is_variadic);
    let fixed_count = if has_variadic {
        params.len() - 1
    } else {
        params.len()
    };
    let mut slots: Vec<Option<ResolvedCallArg>> = vec![None; params.len()];
    let mut var_items: Vec<Expr> = Vec::new();
    let mut next_pos = 0usize;
    let mut seen_named = false;
    for a in args {
        if let Some(ref k) = a.name {
            seen_named = true;
            if let Some(idx) = params[..fixed_count].iter().position(|p| p.name == *k) {
                if slots[idx].is_none() {
                    slots[idx] = Some(ResolvedCallArg {
                        arg: CallArg {
                            name: None,
                            value: a.value.clone(),
                        },
                        is_default: false,
                    });
                }
            }
        } else if !seen_named && next_pos < fixed_count {
            slots[next_pos] = Some(ResolvedCallArg {
                arg: CallArg {
                    name: None,
                    value: a.value.clone(),
                },
                is_default: false,
            });
            next_pos += 1;
        } else if !seen_named && has_variadic {
            var_items.push(a.value.clone());
        }
    }
    if has_variadic {
        let pack_span = var_items
            .first()
            .zip(var_items.last())
            .map(|(a, b)| a.span.merge(b.span))
            .unwrap_or_default();
        slots[fixed_count] = Some(ResolvedCallArg {
            arg: CallArg {
                name: None,
                value: Expr {
                    kind: ExprKind::List(var_items),
                    span: pack_span,
                },
            },
            is_default: false,
        });
    }
    for (idx, p) in params[..fixed_count].iter().enumerate() {
        if slots[idx].is_none() {
            if let Some(ref def) = p.default {
                slots[idx] = Some(ResolvedCallArg {
                    arg: CallArg {
                        name: None,
                        value: def.clone(),
                    },
                    is_default: true,
                });
            }
        }
    }
    slots
}

fn sanitize_overload_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "Any".into()
    } else {
        out
    }
}

fn canonical_scalar_overload_key(name: &str) -> Option<&'static str> {
    match name {
        "Int" | "Int64" | "ISize" => Some("Int"),
        "Float" | "Float64" => Some("Float"),
        "Int8" | "CChar" => Some("Int8"),
        "Int16" => Some("Int16"),
        "Int32" | "CInt" => Some("Int32"),
        "UInt8" | "Byte" => Some("UInt8"),
        "UInt16" => Some("UInt16"),
        "UInt32" | "CUInt" => Some("UInt32"),
        "UInt64" | "USize" | "CSize" => Some("UInt64"),
        "Float16" => Some("Float16"),
        "BFloat16" => Some("BFloat16"),
        "Float32" => Some("Float32"),
        _ => None,
    }
}

fn erased_type_key_rec(
    ty: &TypeExpr,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    type_params: &[String],
    depth: usize,
) -> String {
    if depth > 8 {
        return "Any".into();
    }
    match ty {
        TypeExpr::Named { name, args, .. } => {
            if args.is_empty() {
                if let Some(idx) = type_params.iter().position(|tp| tp == name) {
                    return format!("T{}", idx);
                }
            }
            if let Some(alias) = type_aliases.get(name) {
                let instantiated = instantiate_alias_base(alias, args);
                return erased_type_key_rec(&instantiated, type_aliases, type_params, depth + 1);
            }
            let head = canonical_scalar_overload_key(name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| sanitize_overload_ident(name));
            // Normalize `Tensor2D[Float32]` / `NdTensor[Float32]` default DType to match bare `Tensor2D` / `NdTensor`
            if (head == "Tensor2D" || head == "NdTensor") && args.len() == 1 {
                let a0 = erased_type_key_rec(&args[0], type_aliases, type_params, depth + 1);
                if a0 == "Float32" {
                    return head;
                }
                return format!("{}_{}", head, a0);
            }
            if args.is_empty() {
                head
            } else {
                let arg_keys: Vec<String> = args
                    .iter()
                    .map(|a| erased_type_key_rec(a, type_aliases, type_params, depth + 1))
                    .collect();
                format!("{}_{}", head, arg_keys.join("_"))
            }
        }
        TypeExpr::Dyn { interface, args, .. } => {
            let head = format!("dyn_{}", sanitize_overload_ident(interface));
            if args.is_empty() {
                head
            } else {
                let arg_keys: Vec<String> = args
                    .iter()
                    .map(|a| erased_type_key_rec(a, type_aliases, type_params, depth + 1))
                    .collect();
                format!("{}_{}", head, arg_keys.join("_"))
            }
        }
        TypeExpr::Tuple(es, _) => {
            let elem_keys: Vec<String> = es
                .iter()
                .map(|e| erased_type_key_rec(e, type_aliases, type_params, depth + 1))
                .collect();
            format!("Tuple{}_{}", es.len(), elem_keys.join("_"))
        }
        TypeExpr::Fn { params, ret, .. } => {
            let pkeys: Vec<String> = params
                .iter()
                .map(|p| erased_type_key_rec(p, type_aliases, type_params, depth + 1))
                .collect();
            let rkey = ret
                .as_ref()
                .map(|r| erased_type_key_rec(r, type_aliases, type_params, depth + 1))
                .unwrap_or_else(|| "Unit".into());
            if pkeys.is_empty() {
                format!("Fn0__{}", rkey)
            } else {
                format!("Fn{}_{}__{}", params.len(), pkeys.join("_"), rkey)
            }
        }
        TypeExpr::Array { elem, len, .. } => {
            let ekey = erased_type_key_rec(elem, type_aliases, type_params, depth + 1);
            format!("Arr{}_{}", len, ekey)
        }
    }
}

/// Computes the canonical erased base-type key for overload resolution and deterministic mangling
/// (strips refinement predicates, expands type aliases, normalizes scalar synonyms like `Int64` -> `Int`).
pub fn erased_type_key(ty: &TypeExpr, type_aliases: &BTreeMap<String, TypeAliasDecl>) -> String {
    erased_type_key_rec(ty, type_aliases, &[], 0)
}

/// Computes the canonical erased parameter signature key for an overloaded function or method.
pub fn overload_sig_key(
    params: &[ParamDecl],
    type_params: &[String],
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> String {
    if params.is_empty() {
        return "unit".into();
    }
    params
        .iter()
        .map(|p| {
            if p.name == "self" {
                "self".to_string()
            } else if p.is_variadic {
                format!("Var__{}", erased_type_key_rec(&p.ty, type_aliases, type_params, 0))
            } else {
                erased_type_key_rec(&p.ty, type_aliases, type_params, 0)
            }
        })
        .collect::<Vec<_>>()
        .join("__")
}

/// Deterministic lowered symbol name for an overloaded function/method (`abs__ov__Int`, `abs__ov__Float`).
pub fn mangled_overload_name(base_name: &str, sig_key: &str) -> String {
    format!("{}__ov__{}", base_name, sig_key)
}

/// Human-readable parameter type list for overload diagnostics (e.g. `(Int, Int)` or `(Int, ...Int)`).
pub fn format_overload_param_sig(params: &[ParamDecl]) -> String {
    let parts: Vec<String> = params
        .iter()
        .filter(|p| p.name != "self")
        .map(|p| {
            if p.is_variadic {
                format!("...{}: {}", p.name, p.ty.display_name())
            } else if p.default.is_some() {
                format!("{}: {} = ...", p.name, p.ty.display_name())
            } else {
                format!("{}: {}", p.name, p.ty.display_name())
            }
        })
        .collect();
    format!("({})", parts.join(", "))
}

/// Resolves positional, keyword-named (`DType = Float16`), default (`DType = Float32`),
/// and variadic const-pack (`...Shape Int`) type arguments into `(param_bindings, variadic_pack)`.
pub fn resolve_type_args(
    type_params: &[String],
    defaults: &BTreeMap<String, TypeExpr>,
    variadic_param: Option<&str>,
    raw_args: &[TypeExpr],
) -> (BTreeMap<String, TypeExpr>, Vec<TypeExpr>) {
    let mut bindings: BTreeMap<String, TypeExpr> = BTreeMap::new();
    let mut positional: Vec<TypeExpr> = Vec::new();
    for arg in raw_args {
        if let Some((k, v)) = arg.as_named_arg() {
            bindings.insert(k.to_string(), v.clone());
        } else {
            positional.push(arg.clone());
        }
    }
    let mut variadic_pack: Vec<TypeExpr> = Vec::new();
    if let Some(vp) = variadic_param {
        let vp_idx = type_params.iter().position(|p| p == vp).unwrap_or(0);
        let mut pos_iter = positional.into_iter();
        // Bind fixed parameters appearing before `...vp`
        for p in type_params.iter().take(vp_idx) {
            if !bindings.contains_key(p) {
                if let Some(a) = pos_iter.next() {
                    bindings.insert(p.clone(), a);
                }
            }
        }
        // Remaining positional arguments form the variadic pack (e.g. `Tensor[1, 1, 2, 3, 4]`)
        variadic_pack.extend(pos_iter);
    } else {
        let mut pos_iter = positional.into_iter();
        for p in type_params {
            if !bindings.contains_key(p) {
                if let Some(a) = pos_iter.next() {
                    bindings.insert(p.clone(), a);
                }
            }
        }
    }
    // Fill any omitted parameters from defaults (`DType = Float32`)
    for p in type_params {
        if variadic_param != Some(p.as_str()) && !bindings.contains_key(p) {
            if let Some(def) = defaults.get(p) {
                bindings.insert(p.clone(), def.clone());
            }
        }
    }
    (bindings, variadic_pack)
}

/// Recursively substitutes type parameters inside a `TypeExpr` (e.g. `Tensor2D[DType]` -> `Tensor2D[Float16]`).
pub fn instantiate_type_expr(ty: &TypeExpr, subst: &BTreeMap<String, TypeExpr>) -> TypeExpr {
    if subst.is_empty() {
        return ty.clone();
    }
    if let Some((k, v)) = ty.as_named_arg() {
        let span = match ty {
            TypeExpr::Named { span, .. } => *span,
            _ => Span::default(),
        };
        return TypeExpr::named_arg(k.to_string(), instantiate_type_expr(v, subst), span);
    }
    match ty {
        TypeExpr::Named { name, version, args, span } => {
            if args.is_empty() && version.is_none() {
                if let Some(rep) = subst.get(name) {
                    return rep.clone();
                }
            }
            TypeExpr::Named {
                name: name.clone(),
                version: version.clone(),
                args: args.iter().map(|a| instantiate_type_expr(a, subst)).collect(),
                span: *span,
            }
        }
        TypeExpr::Dyn { interface, args, span } => TypeExpr::Dyn {
            interface: interface.clone(),
            args: args.iter().map(|a| instantiate_type_expr(a, subst)).collect(),
            span: *span,
        },
        TypeExpr::Tuple(es, span) => {
            TypeExpr::Tuple(es.iter().map(|e| instantiate_type_expr(e, subst)).collect(), *span)
        }
        TypeExpr::Fn { params, ret, span } => TypeExpr::Fn {
            params: params.iter().map(|p| instantiate_type_expr(p, subst)).collect(),
            ret: ret.as_ref().map(|r| Box::new(instantiate_type_expr(r, subst))),
            span: *span,
        },
        TypeExpr::Array { elem, len, span } => TypeExpr::Array {
            elem: Box::new(instantiate_type_expr(elem, subst)),
            len: *len,
            span: *span,
        },
    }
}

/// Instantiates the base type of a `TypeAliasDecl` using positional, keyword-named, and default arguments
/// (e.g. `Matrix[4, 8]` -> `Tensor2D[Float32]`, `Matrix[4, 8, DType = Float16]` -> `Tensor2D[Float16]`).
pub fn instantiate_alias_base(ta: &TypeAliasDecl, raw_args: &[TypeExpr]) -> TypeExpr {
    if ta.type_params.is_empty() {
        return ta.base.clone();
    }
    let (bindings, _) = resolve_type_args(
        &ta.type_params,
        &ta.type_param_defaults,
        ta.variadic_param.as_deref(),
        raw_args,
    );
    instantiate_type_expr(&ta.base, &bindings)
}

fn type_arg_to_const_expr(arg: &TypeExpr) -> Option<Expr> {
    if let TypeExpr::Named { name, args: inner, span, .. } = arg {
        if inner.is_empty() {
            if let Ok(iv) = name.parse::<i64>() {
                return Some(Expr { kind: ExprKind::Int(iv), span: *span });
            } else if let Ok(fv) = name.parse::<f64>() {
                return Some(Expr { kind: ExprKind::Float(fv), span: *span });
            } else if !name.is_empty() {
                return Some(Expr { kind: ExprKind::Ident(name.clone()), span: *span });
            }
        }
    }
    None
}

/// Instantiates const/value parameters & variadic dimension packs (`...Shape Int`) on a parameterized
/// refinement `TypeAliasDecl` (e.g. `Matrix[4, 8, DType = Float16]`, `Tensor[1, 1, 2, 3, 4]`).
pub fn instantiate_alias_predicate(ta: &TypeAliasDecl, args: &[TypeExpr]) -> Option<Expr> {
    let pred = ta.predicate.as_ref()?;
    if ta.type_params.is_empty() {
        return Some(pred.clone());
    }
    let (bindings, variadic_pack) = resolve_type_args(
        &ta.type_params,
        &ta.type_param_defaults,
        ta.variadic_param.as_deref(),
        args,
    );
    let mut const_map: BTreeMap<String, Expr> = BTreeMap::new();
    for (tp, arg) in &bindings {
        if let Some(ce) = type_arg_to_const_expr(arg) {
            if !matches!(&ce.kind, ExprKind::Ident(s) if s == tp) {
                const_map.insert(tp.clone(), ce);
            }
        }
    }
    let mut out = pred.clone();
    if let Some(vp) = &ta.variadic_param {
        let pack_exprs: Vec<Expr> = variadic_pack
            .iter()
            .filter_map(type_arg_to_const_expr)
            .collect();
        out = subst_variadic_pack_in_expr(&out, vp, &pack_exprs);
    }
    if const_map.is_empty() {
        Some(out)
    } else {
        Some(subst_const_idents_in_expr(&out, &const_map))
    }
}

fn subst_variadic_pack_in_expr(expr: &Expr, pack_name: &str, pack: &[Expr]) -> Expr {
    let sp = expr.span;
    match &expr.kind {
        // `len(Shape)` -> constant rank `Int(pack.len())`
        ExprKind::Call { callee, args }
            if args.len() == 1
                && matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == pack_name) =>
        {
            Expr { kind: ExprKind::Int(pack.len() as i64), span: sp }
        }
        // `prod(Shape)` -> folded integer product (or symbolic `d0 * d1 * ...` product!)
        ExprKind::Call { callee, args }
            if args.len() == 1
                && matches!(&callee.kind, ExprKind::Ident(f) if f == "prod")
                && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == pack_name) =>
        {
            if pack.is_empty() {
                return Expr { kind: ExprKind::Int(1), span: sp };
            }
            let all_ints: Option<i64> = pack.iter().try_fold(1i64, |acc, e| match e.kind {
                ExprKind::Int(n) => acc.checked_mul(n),
                _ => None,
            });
            if let Some(p) = all_ints {
                return Expr { kind: ExprKind::Int(p), span: sp };
            }
            let mut acc = pack[0].clone();
            for item in &pack[1..] {
                acc = Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Mul,
                        left: Box::new(acc),
                        right: Box::new(item.clone()),
                    },
                    span: sp,
                };
            }
            acc
        }
        // `init_prod(Shape)` -> product of all dims except last (batch/leading dims)
        ExprKind::Call { callee, args }
            if args.len() == 1
                && matches!(&callee.kind, ExprKind::Ident(f) if f == "init_prod")
                && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == pack_name) =>
        {
            if pack.len() <= 1 {
                return Expr { kind: ExprKind::Int(1), span: sp };
            }
            let init = &pack[..pack.len() - 1];
            if let Some(p) = init.iter().try_fold(1i64, |acc, e| match e.kind {
                ExprKind::Int(n) => acc.checked_mul(n),
                _ => None,
            }) {
                return Expr { kind: ExprKind::Int(p), span: sp };
            }
            let mut acc = init[0].clone();
            for item in &init[1..] {
                acc = Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Mul,
                        left: Box::new(acc),
                        right: Box::new(item.clone()),
                    },
                    span: sp,
                };
            }
            acc
        }
        // `Shape[i]` with constant index (supports negative Python/PyTorch-style indexing `Shape[-1]`, `Shape[-2]`)
        ExprKind::Index { target, index }
            if matches!(&target.kind, ExprKind::Ident(s) if s == pack_name) =>
        {
            let idx_opt = match &index.kind {
                ExprKind::Int(n) => Some(*n),
                ExprKind::Unary { op: UnOp::Neg, expr: inner } => match inner.kind {
                    ExprKind::Int(n) => Some(-n),
                    _ => None,
                },
                _ => None,
            };
            if let Some(idx) = idx_opt {
                let resolved = if idx < 0 {
                    (pack.len() as i64) + idx
                } else {
                    idx
                };
                if resolved >= 0 && (resolved as usize) < pack.len() {
                    return pack[resolved as usize].clone();
                }
            }
            expr.clone()
        }
        // `Shape` as a list literal `[d0, d1, ...]`
        ExprKind::Ident(s) if s == pack_name => Expr {
            kind: ExprKind::List(pack.to_vec()),
            span: sp,
        },
        ExprKind::Binary { op, left, right } => Expr {
            kind: ExprKind::Binary {
                op: *op,
                left: Box::new(subst_variadic_pack_in_expr(left, pack_name, pack)),
                right: Box::new(subst_variadic_pack_in_expr(right, pack_name, pack)),
            },
            span: sp,
        },
        ExprKind::Unary { op, expr: e } => Expr {
            kind: ExprKind::Unary {
                op: *op,
                expr: Box::new(subst_variadic_pack_in_expr(e, pack_name, pack)),
            },
            span: sp,
        },
        ExprKind::Call { callee, args } => Expr {
            kind: ExprKind::Call {
                callee: Box::new(subst_variadic_pack_in_expr(callee, pack_name, pack)),
                args: args
                    .iter()
                    .map(|a| CallArg {
                        name: a.name.clone(),
                        value: subst_variadic_pack_in_expr(&a.value, pack_name, pack),
                    })
                    .collect(),
            },
            span: sp,
        },
        ExprKind::Field { target, field } => Expr {
            kind: ExprKind::Field {
                target: Box::new(subst_variadic_pack_in_expr(target, pack_name, pack)),
                field: field.clone(),
            },
            span: sp,
        },
        ExprKind::Index { target, index } => Expr {
            kind: ExprKind::Index {
                target: Box::new(subst_variadic_pack_in_expr(target, pack_name, pack)),
                index: Box::new(subst_variadic_pack_in_expr(index, pack_name, pack)),
            },
            span: sp,
        },
        _ => expr.clone(),
    }
}

fn subst_const_idents_in_expr(expr: &Expr, map: &BTreeMap<String, Expr>) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Ident(s) => {
            if let Some(rep) = map.get(s) {
                return rep.clone();
            }
            expr.kind.clone()
        }
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(subst_const_idents_in_expr(left, map)),
            right: Box::new(subst_const_idents_in_expr(right, map)),
        },
        ExprKind::Unary { op, expr: e } => ExprKind::Unary {
            op: *op,
            expr: Box::new(subst_const_idents_in_expr(e, map)),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(subst_const_idents_in_expr(callee, map)),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: subst_const_idents_in_expr(&a.value, map),
                })
                .collect(),
        },
        ExprKind::Field { target, field } => ExprKind::Field {
            target: Box::new(subst_const_idents_in_expr(target, map)),
            field: field.clone(),
        },
        ExprKind::Index { target, index } => ExprKind::Index {
            target: Box::new(subst_const_idents_in_expr(target, map)),
            index: Box::new(subst_const_idents_in_expr(index, map)),
        },
        ExprKind::Cast { expr: e, ty } => ExprKind::Cast {
            expr: Box::new(subst_const_idents_in_expr(e, map)),
            ty: ty.clone(),
        },
        ExprKind::Quantifier {
            is_forall,
            var,
            lo,
            hi,
            body,
        } => {
            let mut inner = map.clone();
            inner.remove(var);
            ExprKind::Quantifier {
                is_forall: *is_forall,
                var: var.clone(),
                lo: Box::new(subst_const_idents_in_expr(lo, map)),
                hi: Box::new(subst_const_idents_in_expr(hi, map)),
                body: Box::new(subst_const_idents_in_expr(body, &inner)),
            }
        }
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}
