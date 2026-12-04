# ADR-0005　库作者如何用属性、派生和宏扩展 Taut

2026-12-01 · **已实现并定稿**（原设计评审于 2026-11-30）。已落地用户可扩展 `@derive_impl(Trait)` 编译期派生生成器、`FieldInfo.attrs` / `TypeInfo.attrs` / `TypeInfo.variants` / `has_attr(info, "name")` 反射 API 以及显式卫生宏 `retry!`；普通用户属性继续保持纯元数据（不可隐式改写任意函数体）。

库作者可以用普通属性提供元数据，用 `@derive` + `@derive_impl(Trait)` 为类型生成接口实现，用显式宏生成调用位置的代码。能够用普通函数和闭包清楚表达的行为，优先采用函数。生成的代码遵循与手写代码相同的名字解析、类型检查和契约验证规则。[ADR-0002 接口与实现](0002-interfaces-comptime-and-stdlib.md) · [ADR-0004 宏的词法绑定](0004-quote-refinements-and-state-machines.md)

## 为类型派生行为

以下用法现已可编译运行。`RedactedDebug` 由库通过 `@derive_impl(RedactedDebug)` 编译期函数提供，读取记录字段及其 `@redact` 属性元数据（`has_attr(f, "redact")`），生成普通的 `impl RedactedDebug for Account`：

```taut,ignore
@derive_impl(RedactedDebug)
pub comptime fn derive_redacted_debug(info TypeInfo) Text { ... }

@derive(RedactedDebug)
record Account {
    name Text
    @redact token Text
}

pub fn example() Text {
    let account = Account { name = "Ada", token = "secret" }
    account.redacted_debug()   // Account(name=Ada, token=***)
}
```

`@redact` 给字段附上可读取的标记。它对日志的影响来自派生器生成的 `redacted_debug` 方法。其他方法如序列化有各自的规则。库的使用者应能查看生成的实现，了解派生器怎样处理已标记字段和以后新增的字段。

编译器除内建派生（如 `Eq`、`Hash`）和 Web 路由属性扫描外，现已向库作者开放完整派生入口：使用 `@derive_impl(TraitName)` 标注 `comptime fn(info TypeInfo) Text` 即可注册派生器，通过 `TypeInfo.fields`、`TypeInfo.attrs`、`TypeInfo.variants`、`FieldInfo.attrs` 与 `has_attr(info, "attr_name")` 读取属性元数据并生成普通接口实现。[现有派生](../../crates/taut-syntax/src/derive.rs) · [路由属性](../../std/web/app.taut) · [编译期派生实现](../../crates/taut-syntax/src/comptime.rs)

## 在源码中标出会重复执行的范围

假设库提供一个重试策略，遇到临时错误最多共尝试三次。用普通函数可以这样写：

```taut,ignore
fn load(path Text) Result[Text, ReadError] {
    count_load()
    retry(3, || read_once(path))
}
```

如果库还要检查传入的表达式结构或根据调用位置生成诊断，可以提供显式宏，将最后一行写为 `retry!(3, read_once(path))`。两种写法的调用方都写 `load(path)`。前两次读取失败、第三次成功时，`count_load()` 执行一次，`read_once(path)` 执行三次。`retry` 和 `retry!` 都是用来说明扩展机制的假设库接口。

显式宏可以利用卫生 quote 避免名字捕获。表达式求值几次取决于展开内容。库作者应说明哪段表达式允许重复求值，并用带副作用的输入检验次数。

## 普通属性的改写权限

本轮开放的是读取属性元数据和显式派生。把普通用户属性升级为可任意改写已有函数的机制，留待有具体需求时另行评审。以假设的 `@retry(3)` 为例，若它重跑整个 `load` 函数体，上例中的调用计数也会增至三次。和事务属性组合时，还需要区分每次尝试各开一个事务和多次尝试共用一个事务。再次评审时，应拿出显式包装难以清楚表达的用例，并说明展开顺序、作用域退出以及前置和后置条件的检查时机。编译器已有的 `@gpu.kernel` 等内建属性按各自的定义解释。

## 定稿后的验收示例

- 派生示例生成可检查的接口实现。调用示例返回约定的脱敏文本，生成的方法若违反接口签名或契约，编译器给出相应诊断。
- 在同一条测试中，直接读取 `account.token` 得到原始文本，调用派生方法得到包含 `token=***` 的日志。
- 在两次临时失败后成功的场景，对显式重试范围内外分别计数。JIT 与 LLVM AOT 都应得到一次业务调用和三次读取。

## 2026-12-04 演进定稿：可导入模块属性与纯 Taut 静态检验领域（`@comptime.check`）

为彻底消除全局属性名冲突并允许用户按一等能力构建自定义 Domain（例如架构分层校验、拓扑约束求解、死锁检测等），在保持“普通属性不隐式改写函数体”的原则下，开放了 3 项最小正交原语：

1. **模块限定属性解析与 `E0216`**：库模块只需声明无前缀的 `pub attr get(path Text)`；调用方通过标准 `import std.web.app as web` / `import std.nn.gpu as g` / `import std.lock` 解析 `@web.get` / `@g.kernel` / `@lock.lattice`，内部统一以 `attr_id(get)` 获取全局唯一规范 ID，两个独立包声明同名属性零冲突；未定义或未导入属性静态报 `E0216`。
2. **全量只读反射补齐**：在 `fns_with_attr` / `records_with_attr` / `TypeInfo` 基础上新增 `types_with_attr`、`enums_with_attr`、`impls_with_attr`、`all_impls` 与调用图反射 `callees_of(fn_info)`。
3. **编译期检验钩子与构建产物**：`@comptime.check` 标注的 `comptime fn()` 在宏与派生展开后自动运行，可通过 `compile_error_at(span, code, msg[, notes])` 输出带精准源码位置和错误码的静态诊断，并通过 `comptime_emit_artifact(key, payload)` 输出结构化清单。

标准库中的 `@sync.*`（[std/sync/topology.taut](../../std/sync/topology.taut)）与 `@lock.*`（[std/lock/lock.taut](../../std/lock/lock.taut)，含跨函数传递死锁检验）均已彻底移出 Rust 编译器内核，完全以纯 Taut 元编程实现。
