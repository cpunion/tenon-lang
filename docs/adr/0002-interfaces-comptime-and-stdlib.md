# ADR-0002：接口与实现（静态/动态双轨）、`comptime` 派生序列化、轻量 `@evolve.schema` 与标准库分层架构

- **状态**：已批准（Accepted — 2026-11-24）
- **关联文档**：[ADR-0001](0001-architecture-decisions.md)（延续 D02 极简核心、D03 MVS + Perceus、D05 Fail-Closed 精化契约、D12 `loom/Go` 简洁语法）

---

## 1. 接口与实现：统一 `interface` + 显式 `impl` + 静态/`dyn` 双轨

### 1.1 语法与定位
- **`interface`**：定义行为与形式化契约（区别于专用于分布式状态机的 `protocol state_machine`），允许方法携带 `pure`、`async`、`@mem.no_heap`、`requires`、`ensures` 与关联类型。
- **显式 `impl Type { ... }`**：为任意类型（`record` / `enum` / 内置类型）提供固有方法（支持 `x.method(args)` 流畅调用）。
- **显式 `impl Interface for Type { ... }`**：显式声明实现并作为 L0/L1 契约证明（Liskov 行为子类型检查）的编译期锚点。

```taut,ignore
pub interface Tool {
    pure fn name(self) Text
    pure fn schema(self) JsonValue
    fn execute(self, workspace Text, args JsonValue) Result[Text, Text]
}

pub record ShellTool {
    timeout_ms Positive
}

impl Tool for ShellTool {
    pure fn name(self) Text { "shell" }
    pure fn schema(self) JsonValue { ... }
    fn execute(self, workspace Text, args JsonValue) Result[Text, Text] { ... }
}
```

### 1.2 静态分发 vs 动态分发（同一份 `interface`，按需选择）
- **静态接口（零开销单态化）**：
  - 语法：泛型约束 `fn run[T Tool](t T)` 或 `fn write_json[W Writer](inout w W, v JsonValue)`
  - 语义：编译期单态化特化，0 虚表、0 间接调用、0 装箱，完全兼容 `@mem.no_heap`。
- **动态接口（`dyn Interface`）**：
  - 语法：显式存在类型 `dyn Tool`、`List[dyn Tool]`、`dyn LlmProvider`、`dyn FileSystem`
  - 语义：底层表示为 **Perceus 2-field 胖对象 `(data_handle, vtable_ptr)`**（`rc_mask` 追踪 `data_handle` 是否为 RC 对象），完全遵循 MVS 值语义与 Perceus 自动零泄漏回收；静态静态检查对象安全性（`E0506`），并在 `@mem.no_heap` 中禁止隐式装箱（`E0701`）。

### 1.3 编译期静态校验规则（`taut-verify`）
- `E0501`：缺少 `interface` 必需方法
- `E0502`：`impl` 方法签名（参数个数、`inout`、返回类型）与 `interface` 不一致
- `E0503`：`impl` 违背 `interface` 的效应要求（如接口要求 `pure` 或 `@mem.no_heap`）
- `E0504`：`impl` 违背 `interface` 的行为契约（L0/L1 证明 `ensures` / `requires` 不满足 Liskov 替换）
- `E0505`：类型未实现所要求的 `interface`（泛型约束或 `dyn I` 转换）
- `E0506`：`dyn I` 使用了非对象安全的 `interface`

---

## 2. 自定义结构序列化：`comptime` 元信息 + 显式 `@derive` + 精化单源真相

- **接口解耦**：`ToJson` / `FromJson` / `JsonSchema`（及通用 `Serialize`/`Deserialize` 协议）。
- **显式 `@derive(ToJson, FromJson, JsonSchema)`**：
  - 编译器基于记录/枚举的编译期字段与变体元信息（`fields_of` / `variants_of` 模型），自动生成标准 `impl`：
    - 支持 `@rename("...")`、`@skip`、`@skip_if_none`、字段默认值、`@tag("type")` 内部标签枚举；
    - 反序列化自动过精化不变量门禁（`Date`、`SliceRange`、`SafeRelPath`、`TokenUsage` 等字段与 `where` 约束），返回带路径的结构化错误（`JsonError`），绝不绕过精化类型；
    - `@derive(JsonSchema)` 从同一份 `record` 定义自动输出标准 JSON Schema（含从精化区间推导的 `minimum`/`maximum`），彻底消除 LLM Tool Schema 与参数解析之间的漂移。

---

## 3. 版本驱动的轻量 `@evolve.schema`（修订 ADR-0001 D06）

- **以版本对 `(v1, v2)` 为演化依据**，记录定义本身保持 100% 纯净可读，无需在每个字段上写 `@evolve.field(N)`；
- `@evolve.schema` 参数可选，缺省即以记录名作为实体 ID；
- 同名字段默认按字段名对齐，`taut evolve check` 同时检查 **字段类型变更**（如 `Text -> Int64`、`Int64 -> Option[Int64]`）、**精化范围收窄/放宽**、**新增/删除字段**；
- `@from("old")` 与 `@evolve.field(N)` 可辅助识别改名或具有稳定编号的字段。需要转换数据时，采用下述入口。

<a id="migration-functions"></a>

### 迁移用普通纯函数，显式登记版本与承诺

**2026-12-02 已定稿实现（详见 [ADR-0006](0006-syntax-convergence.md)）。** 作者用普通 `pure fn` 实现转换，并在升级函数上使用 `@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade, reup = reupgrade, retain = ["note"], allow_loss = [...])` 显式登记实体、起止版本、降级/再升级函数与字段保留策略，零新增关键字。现有 `evolution T: v1 <-> v2 { up / down }` 块继续兼容；两个入口在 `taut evolve check` 中共用同一套前端静态审计与 Z3 双向透镜验证规则。

例如，旧版订单允许金额为 0，新版要求金额大于 0。下面是可运行的普通函数片段，`OrderV1` 和 `OrderV2` 各有一个满足相应约束的 `amount` 字段。两个旧订单的金额 0 和 1 升级后都是 1，归档枚举保留回滚所需的区别。

```taut
enum Archive { WasZero, Unchanged }

pure fn upgrade(old OrderV1) (OrderV2, Archive) {
    if old.amount == 0 {
        (OrderV2 { amount = 1 }, WasZero)
    } else {
        (OrderV2 { amount = old.amount }, Unchanged)
    }
}

pure fn downgrade(cur OrderV2, mark Archive) OrderV1 {
    match mark {
        WasZero if cur.amount == 1 => OrderV1 { amount = 0 }
        _ => OrderV1 { amount = cur.amount }
    }
}
```

若登记“全部旧值可升级”，验证器需要验证每个合法旧值均能完成转换并满足新版约束。若还登记“原样回滚”，则对每个旧值 `x`，取函数实际返回的 `(y, archive) = upgrade(x)`，验证 `downgrade(y, archive) == x`。

**在线回滚对新数据的默认承诺（已确认：方案 A · 字段级正交保留 + 再升级合并）。** 针对真实读写场景「v2 写入 `note = Some("vip")` → 回滚到 v1 → v1 将 `amount` 改为 `5` → 再次升级到 v2」：
- **默认承诺**：再升级后 v2 **同时保留原 `note = Some("vip")` 与 v1 新改的 `amount = 5`**（归档仅在 `amount` 仍为升级填充值 `1` 时恢复旧 `0`，v1 改写为 `5` 后以新值为准）。
- **对归档格式与存储适配器的约束**：v2 新增的保留字段（`retained_v2_fields`）与 v1 窄化残差归档（`downgrade_archive`）在物理上正交存储（独立列/旁表），v1 写操作仅更新 v1 拥有字段、不擦除已保留的 v2 列。
- **跨字段耦合与验证器义务**：若新增字段与旧字段存在耦合不变量，须在 `reup(current_v1, retained_v2..., prev_arch)` 中显式修复或声明 `allow_loss(field)`。验证器静态证明 `reup` 产出合法 `V2`、保留所有未声明丢失的 `retain` 字段、保留已满足 `V2` 的 v1 写入，且再次回滚仍满足 `down(reup(current)) == current`。[现有版本对示例](../../examples/evolution/order_v2.taut)

**验证器修复与验收。** 迁移验证器已重写为读取实际 AST 返回值的符号求值与 Z3 证明引擎（[evolve.rs](../../crates/taut-verify/src/evolve.rs)），统一覆盖 `evolution` 块与普通 `pure fn` 入口（`verify_pure_migration_fns`）：
- 按真实返回的归档载荷与 `down()` 的实际 `match` 模式/守卫/形参名求值，不再硬编码 `amount` 或把升级条件冒充归档存在性；
- 省略恢复旧金额 `0` 的归档时，返回 `roundtrip_proved=false`、`safe_to_release=false` 并输出 Z3 反例 `amount = 0`；
- 全字段检查 `Totality`（Law 1）、`Round-Trip`（Law 2）、新增字段 `retain`/`allow_loss` 覆盖（Law 3a）与 `reup` 合并保留（Law 3b），对不可编码谓词/表达式严格 fail-closed，且不允许 `WideningBackwardSafe` 绕过失败的显式透镜。允许字段丢失时，降级结果仍须满足完整 V1 约束。整数转换按目标位宽和符号求值；可建模的纯函数按调用路径检查前置条件和函数体。

SQLite 订单回归使用导出的扩表 DDL 及示例中的 `up`、`down`、`reup` 函数体。每个版本重新打开同一个磁盘数据库，最后读回金额 5、备注 `vip`，并确认旧的零金额归档已清除。该记录覆盖单行、顺序写入的 SQLite 适配场景。[存储回归](../../crates/taut-cli/tests/evolution_storage.rs)

---

## 4. 四层正交标准库架构（`std/` 与应用/SDK 解耦）

```text
std/
├── core/         # Layer 0: 零 OS 依赖、纯计算（types, ops, option, result）
├── text/         # Layer 1: 文本方法、O(n) TextBuilder、数字解析
├── collections/  # Layer 1: 值语义容器（Map 等，Perceus COW）
├── encoding/     # Layer 2: json (JsonValue + ToJson/FromJson/JsonSchema + @derive), dotenv
└── os/           # Layer 3: io (Reader/Writer), path (SafeRelPath), fs (FileSystem/OsFs/FsError), env, process, http (通用 HTTP/SSE)
```

- 业务/AI SDK（`LlmProvider`/`OpenAIProvider`、`Tool`/`ShellTool`/文件工具）从 `std/` 移出，放入 `examples/agent/lib/`，保持语言标准库纯净通用。
- `taut-rt` 将 `sys_http_sse_open(url, api_key, body)` 通用化为 `sys_http_open(method, url, headers, body)`，彻底移除运行时中任何特定厂商协议细节。
