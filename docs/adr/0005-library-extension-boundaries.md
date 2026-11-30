# ADR-0005　库作者如何用属性、派生和宏扩展 Tenon

2026-11-30 · 扩展边界已确认，具体 API 随整轮语言设计定稿后开发。

库作者可以用普通属性提供元数据，用 `@derive` 为类型生成接口实现，用显式宏生成调用位置的代码。能够用普通函数和闭包清楚表达的行为，优先采用函数。生成的代码遵循与手写代码相同的名字解析、类型检查和契约验证规则。[ADR-0002 接口与实现](0002-interfaces-comptime-and-stdlib.md) · [ADR-0004 宏的词法绑定](0004-quote-refinements-and-state-machines.md)

## 为类型派生行为

以下是目标用法。`RedactedDebug` 由库提供，读取记录的字段及其元数据，生成普通的 `impl RedactedDebug for Account`。

```tenon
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

基线编译器已为部分类型提供内建派生，例如记录上的 `Eq` 和 `Hash`。Web 标准库也已用属性声明路由，由编译期查询读取。下一步设计的是向库作者开放派生入口。派生器的声明、导入和反射 API 拼写仍待定。[现有派生](../../crates/tenon-syntax/src/derive.rs) · [路由属性](../../std/web/app.tn) · [路由扫描](../../crates/tenon-syntax/src/comptime.rs)

## 在源码中标出会重复执行的范围

假设库提供一个重试策略，遇到临时错误最多共尝试三次。用普通函数可以这样写：

```tenon
fn load(path Text) Result[Text, ReadError] {
    count_load()
    retry(3, || read_once(path))
}
```

如果库还要检查传入的表达式结构或根据调用位置生成诊断，可以提供显式宏，将最后一行写为 `retry!(3, read_once(path))`。两种写法的调用方都写 `load(path)`。前两次读取失败、第三次成功时，`count_load()` 执行一次，`read_once(path)` 执行三次。`retry` 和 `retry!` 都是用来说明扩展机制的假设库接口。

显式宏可以利用卫生 quote 避免名字捕获。表达式求值几次取决于展开内容。库作者应说明哪段表达式允许重复求值，并用带副作用的输入检验次数。

## 普通属性的改写权限

本轮开放的是读取属性元数据和显式派生。把普通用户属性升级为可任意改写已有函数的机制，留待有具体需求时另行评审。以假设的 `@retry(3)` 为例，若它重跑整个 `load` 函数体，上例中的调用计数也会增至三次。和事务属性组合时，还需要区分每次尝试各开一个事务和多次尝试共用一个事务。再次评审时，应拿出显式包装难以清楚表达的用例，并说明展开顺序、作用域退出以及前置和后置条件的检查时机。编译器已有的 `@kernel` 等内建属性按各自的定义解释。

## 定稿后的验收示例

- 派生示例生成可检查的接口实现。调用示例返回约定的脱敏文本，生成的方法若违反接口签名或契约，编译器给出相应诊断。
- 在同一条测试中，直接读取 `account.token` 得到原始文本，调用派生方法得到包含 `token=***` 的日志。
- 在两次临时失败后成功的场景，对显式重试范围内外分别计数。JIT 与 LLVM AOT 都应得到一次业务调用和三次读取。
