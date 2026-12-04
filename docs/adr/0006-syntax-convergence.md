# ADR-0006：语法收敛、核心关键字瘦身与纯函数演化登记

- **状态**：已实现并定稿（Accepted — 2026-12-02）
- **关联文档**：[ADR-0001](0001-architecture-decisions.md) · [ADR-0002](0002-interfaces-comptime-and-stdlib.md) · [ADR-0004](0004-quote-refinements-and-state-machines.md) · [ADR-0005](0005-library-extension-boundaries.md)

---

## 1. 设计目标

遵循 ADR-0001 D02（极简通用语义核心）与 D12（低噪声 `loom/Go` 风格），彻底清理早期原型阶段累积的**无语义死关键字、双轨冗余语法以及污染全局词法表的领域保留字**，确保语言核心只保留正交、唯一且有明确静态/运行期语义的语法结构。

---

## 2. 已移除的死语法与双轨冗余语法

| 移除项 | 原语法 | 移除原因与唯一规范替代 |
| --- | --- | --- |
| `move` 前缀运算符 | `move x` | 解析器直接丢弃该 token（纯空操作）；Taut 由 MVS + MIR 自动 last-use move 分析决定零拷贝移动。 |
| `distinct` 修饰符 | `pub distinct type Id = Int` | 编译器各阶段均未消费 `is_distinct`；名义包装统一使用零开销单字段 `record`。 |
| `satisfies` / `fault_model` 子句 | `protocol P satisfies { ... } laws { fault_model { ... } }` | 全仓零使用；协议模型统一使用 `fault Name when guard { ... }` 与 `invariant Name: expr`。 |
| `T implements I` 中缀表达式 | `comptime if T implements Eq` | 与编译期泛型内建函数重复；统一使用 `implements[T, I]()`（同时移除 `ExprKind::TypeImplements`）。 |
| 非区间 `forall` 绑定语法 | `forall x Int where ... => ...` | 未接通后端且全仓零使用；统一使用已接通 Z3 数组证明的区间量词 `forall i in lo..hi: pred` / `exists i in lo..hi: pred`（同时移除 `ExprKind::Forall`）。 |
| `record` 体内方法定义 | `record R { fn m(self) ... }` | 与 ADR-0002 的 `impl R { ... }` 双轨重复；统一由 `impl Type { ... }` 声明固有方法（移除 `RecordDecl.methods`）。 |
| `record` 体内 `invariant Name:` | `record R { invariant pos: x > 0 }` | 与 `record` 内标准 `where x > 0` 重复；记录级跨字段不变量统一使用 `where expr`（移除 `RecordDecl.invariants`）。 |
| `@sync.axis(Name) { ... }` 嵌套字段块 | `@sync.axis(Intent) { a Int; b Int }` | 特殊解析块且 `FieldDecl.axis` 未被编译器消费；统一使用 ADR-0005 普通字段属性 `@sync.axis(Intent) a Int`。 |
| `quote decl` 别名与 `macro =>` 缩写 | `quote decl { ... }` / `macro m(x) => expr` | 冗余同义写法；统一使用 `quote expr { ... }`、`quote items { ... }` 与块体 `macro m(x) { ... }`。 |

---

## 3. 词法硬关键字瘦身：66 → 38（−42%）

将上述 4 个已删死关键字与 24 个领域/契约局部词从 [lexer.rs](../../crates/taut-syntax/src/lexer.rs) 彻底移出，同时删除 [parser.rs](../../crates/taut-syntax/src/parser.rs) 中的 `contextual_ident_str` 恢复补丁：

- **38 个核心硬关键字（纯通用语言核心）**：
  - 声明与模块：`import`, `as`, `pub`, `type`, `record`, `enum`, `interface`, `impl`, `fn`, `const`, `extern`, `union`（12）
  - 效应与修饰：`pure`, `async`, `await`, `unsafe`, `inout`, `comptime`, `dyn`（7）
  - 控制流与绑定：`let`, `var`, `if`, `else`, `while`, `for`, `in`, `break`, `continue`, `match`, `return`, `defer`（12）
  - 契约与字面量：`where`, `assert`, `mutate`, `true`, `false`（5）
  - **合计 36 个核心硬关键字**（已移除 `bitfield`、`test` 与 `<->`，改为 `@bitfield(T) record` + `@bits(N)` 与 `@test fn`）。
- **仅在局部语法位识别的上下文词（可自由用作变量名、字段名与函数名）**：
  - 契约/量词/元编程：`requires`, `ensures`, `invariant`, `decreases`, `old(...)`, `forall`, `exists`, `ghost { ... }`, `macro`, `quote`, `attr`, `discard`
- **已彻底移除的旧领域 DSL 关键字（零向后兼容，统一收敛为 `@domain.name` 命名空间属性）**：
  - 已删除：`evolution` / `policy` / `archive` / `retain` / `allow_loss`、`protocol` / `state` / `action` / `fault` / `when` / `laws`、`lock_lattice`、`stream`、`reactive` / `view` / `from` / `bounds` / `output`、`subscriber` / `bind` / `pacing` / `local_storage`、`lemma`，以及无 `@` 前缀的 `ghost` 字段/函数修饰。
  - 统一命名空间属性体系：`@gpu.*`、`@mem.*`、`@ffi.*`、`@verify.*`、`@lock.*`、`@evolve.*`、`@sync.*`、`@web.*`、`@db.*`，加核心属性 `@test`、`@ghost`、`@bitfield`/`@bits`、`@must_use`、`@derive`、`@cfg` 等。

用户在普通业务代码中可自由声明 `test`、`bitfield`、`lemma`、`protocol`、`evolution`、`lock_lattice`、`stream`、`view`、`output`、`from`、`bounds`、`policy`、`archive`、`old`、`move`、`distinct` 等标识符，零关键字冲突。

---

## 4. 纯函数演化登记定稿（补齐 ADR-0002 §3）

无需引入任何新关键字或新 AST 节点，复用命名空间属性与普通 `pure fn` 即可向 `taut evolve check` 登记跨版本迁移与保留策略：

```taut,ignore
import std.evolve

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order)
pub pure fn upgrade_order(old Order@v1) (Order@v2, OrderArchive) { ... }

@evolve.retain(cur.note)
pub pure fn downgrade_order(cur Order@v2, mark OrderArchive) Order@v1 { ... }
```

`check_evolution` 对 `@evolve.migration(...)` 执行 `FrontendTypeOracle` 静态审计与 Z3 双向透镜证明（Law 1 / Law 2 / Law 3a / Law 3b），且对非 `pure` 迁移函数、缺失目标函数或重复登记严格 Fail-Closed 拒绝（`E0901`）。
