# ADR-0004　宏的名字绑定、泛型精化与状态转换覆盖

2026-12-01 · **已实现并定稿**（原设计评审于 2026-11-30）。以下核心能力均已在前端解析、静态检查、Cranelift JIT 与 LLVM AOT `-O2` 上端到端验收：
- 卫生 `quote expr { ... }` / `quote items { ... }` / `unquote(x)` 及片段类别不匹配拒绝；
- 泛型精化别名接口约束保留与实例化检查（`type NonNegativeOf[T Zero + PartialOrd] = T where self >= 0`，`E0505`）；
- Maranget 模式矩阵元组/嵌套/守卫 `match` 穷尽性检查（`E0301`）与 `@verify.strict_match`（`E0302` 禁用兜底通配）；
- 接口关联类型替换与泛型单态化（`Self.Event`、`M.Event`、`E0501`）以及 `std/core/ops.taut` 中的 `Zero`、`PartialOrd`、`StateMachine`、`replay`。

本记录延续 ADR-0002 的 `interface` 与显式 `impl`。[接口设计](0002-interfaces-comptime-and-stdlib.md)

## 1. quote 保留名字的词法绑定

在早期基线上，表达式宏按参数名直接替换语法树节点，导致宏内局部变量 `tmp` 意外捕获调用处变量 `tmp`（返回 `2` 而非 `41`）。现已为声明式宏实现展开期词法卫生（per-expansion alpha-renaming）与显式片段语法：

```taut
pub macro add_one(x) { { let tmp = 1; x + tmp } }
pub macro add_one_quoted(x) {
    quote expr {
        let tmp = 1
        unquote(x) + tmp
    }
}
pub macro gen_answer() {
    quote items {
        pub pure fn generated_answer() Int { let tmp = 6; tmp * 7 }
    }
}
```

**已实现的绑定与片段规则。** 每次展开都为模板引入的局部变量、模式绑定和循环变量分配唯一展开标识，再执行 `unquote(x)` 与形参替换；因此模板局部变量绝不捕获调用方绑定，嵌套展开（如 `add_one_quoted!(add_one_quoted!(tmp))`）互不冲突。`quote expr` 用于表达式位置，`quote items`（及别名 `quote decl`）用于顶层声明位置；混用片段类别会在编译期报错 `fragment kind mismatch`。需要单次求值有副作用的入参时，在 `quote expr` 中先 `let val = unquote(x)` 再复用 `val`。

## 2. 泛型精化复用接口约束

**目标写法。** 标准库声明精化别名，使用者在字段、参数或返回值上写具体类型。下面的示例展示从配置边界接收一个可能为负的整数。

```taut
import std.core.ops.*

type NonNegative[T Zero + PartialOrd] = T where self >= 0

record RetryPolicy {
    retries NonNegative[Int]
}

pure fn retry_policy(raw Int) Result[RetryPolicy, Text] {
    let n = (raw as? NonNegative[Int])?
    Ok(RetryPolicy { retries = n })
}
```

`Zero` 提供类型 `T` 的零值，谓词里的字面量 `0` 在 `T` 的上下文中解析。`PartialOrd` 提供允许两个值不可比的比较语义。编译器在别名实例化时检查这些能力，并在构造、传参和返回时检查值是否满足谓词。在基线上，把示例首行换成 `type NonNegative[T] = T where self >= 0`，即可运行同一个配置函数。当前别名解析器会丢弃参数上的接口约束。基线标准库中无类型参数的 `NonNegative` 表示非负 `Int`。[别名解析器](https://github.com/taut-lang/taut/blob/17807b950006805f5f18d63e86d00365014e41e0/crates/taut-syntax/src/parser.rs#L1018) · [现有精化别名](../../std/core/types.taut)

| 用户输入 | 验收结果 |
| --- | --- |
| `RetryPolicy { retries = 3 }` | 接受常量，在构造处满足谓词。 |
| `RetryPolicy { retries = -1 }` | 拒绝构造，指出字段、实际值以及失败的谓词。 |
| `retry_policy(-1)` | 外部输入走显式的可失败转换，返回 `Err`。 |
| `NonNegative[Bool]` | 在类型实例化处指出 `Bool` 缺少 `Zero`。 |
| `NonNegative[Float64]` | 接受正数、正负零和正无穷，拒绝负数、负无穷和 NaN。 |

容器排序继续使用现有的全序 `Ord`。该接口将浮点 NaN 排在最后，因此精化里的数值比较应调用偏序语义。需要有限非负值的业务可以使用 `is_finite(self) && self >= 0.0`，现有 `NonNegFloat` 就采用这个谓词。旧代码中裸写 `NonNegative` 的兼容方式，以及自定义数值类型如何向验证器提供比较契约，留到接口细节审议。[浮点全序实现](../../std/core/ops.taut)

## 3. 状态机先是一张穷尽的转换表

**可运行。** 一台具体的门用两个封闭枚举定义状态和事件。每一格都写出产品行为；返回 `Err` 是对这一格的明确处置。调用方通过 `?` 组合转换。

```taut
enum Door      { Closed, Open }
enum DoorEvent { Push, Pull }
enum DoorError { AlreadyOpen, AlreadyClosed }

impl Door {
    pure fn step(self, event DoorEvent) Result[Door, DoorError] {
        match (self, event) {
            (Closed, Push) => Ok(Open)
            (Closed, Pull) => Err(AlreadyClosed)
            (Open,   Push) => Err(AlreadyOpen)
            (Open,   Pull) => Ok(Closed)
        }
    }
}

pub fn open_then_close(door Door) Result[Door, DoorError] {
    let opened = door.step(Push)?
    opened.step(Pull)
}
```

**已确认的覆盖要求。** 普通 `match` 检查器需要对元组和嵌套模式给出缺失组合。在上例中加入事件 `Timeout` 后，应指出 `(Closed, Timeout)` 和 `(Open, Timeout)`。开发者可分别补上 `Ok(Closed)`，表达“忽略已关闭门的超时”和“超时自动关门”。基线上，在四格中漏掉一格仍可通过元组检查；改写成两层枚举匹配就会报 E0301。[当前穷尽性检查](https://github.com/taut-lang/taut/blob/17807b950006805f5f18d63e86d00365014e41e0/crates/taut-verify/src/checker.rs#L9572)

普通 `match` 可使用通配分支。严格转换表通过函数级属性 `@verify.strict_match` 启用：在 `@verify.strict_match` 函数内禁止顶层兜底通配 `_`（违规报 `E0302`），新增事件时会提示所有缺失组合。对于带数据的 `Pay(amount)`，仅覆盖 `amount > 0` 仍需处理其余值（未覆盖报 `E0301` 并指出 `Pay(_)`）。

### 通用工具通过关联类型描述一台机器

**目标写法。** 普通门可以先使用固有方法。有通用回放等需求时，由实现声明自己的事件和拒绝原因。开发者将上面的 `impl Door` 改为 `impl StateMachine for Door`，在其中声明 `type Event = DoorEvent` 和 `type Rejection = DoorError`，沿用同一个 `step` 方法。

```taut
interface StateMachine {
    type Event
    type Rejection
    pure fn step(self, event Self.Event) Result[Self, Self.Rejection]
}

pure fn replay[M StateMachine](initial M, events List[M.Event])
    Result[M, M.Rejection]
{
    var state = initial
    for event in events {
        state = state.step(event)?
    }
    Ok(state)
}
```

验收时，`replay(Closed, [Push, Pull])` 应得到 `Ok(Closed)`，而 `replay(Closed, [Pull])` 应得到 `Err(AlreadyClosed)`。基线编译器在核对实现签名时会报 E0502，尚需在这一阶段将 `Self.Event` 和 `Self.Rejection` 替换为实现给出的具体类型。

### 协议模型保留独立的验证职责

上面的表描述确定性业务行为。分布式协议在同一状态可以启用多个动作，终态也可以没有后继。模型检查器要从初始状态探索所有可能路径、检查不变量，并在发现违约时给出反例。状态搜索达到上限或转换表达式无法求值时，验收要求为 `Unknown` 或明确的未支持诊断。对生成模型的评估应比较可达状态、故障路径和反例源码位置；通过这些对照后再审议现有协议语法的去留。[协议示例](../../examples/protocols/fenced_lease.taut) · [基线状态探索器](https://github.com/taut-lang/taut/blob/17807b950006805f5f18d63e86d00365014e41e0/crates/taut-verify/src/modelcheck.rs#L341)

## 定稿后的实施顺序

1. 在泛型别名实例化时保留并检查参数约束，同时补齐普通元组 `match` 的穷尽检查。分别以 `NonNegative[Bool]` 和一格缺失的门转换表验收相应行为；前者在标准库接口落地前可用测试接口检验。
2. 落实 `Zero`、`PartialOrd` 与关联类型替换。用重试配置和通用 `replay` 验收业务侧代码及其诊断。

quote 的片段接口定稿后，按第 1 节的绑定规则验收。领域语法迁移另作决定。

用户可扩展的 `derive` 与普通属性的边界已记录在 [ADR-0005](0005-library-extension-boundaries.md)。按数值语义选择实现的方向已确认，具体契约和验收范围见[数值计算、神经网络与跨平台执行设计（审阅稿）](../numerics-and-ml-portability.md)。
