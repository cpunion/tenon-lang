# ADR-0008：标准库稳定化边界、多语言对比设计与独立生态包架构（AI / Web / 桌面与 WebView / 2D·3D 游戏引擎）

- **状态**：已采纳并落地（Accepted — 2026-12-02）
- **关联文档**：[ADR-0002](0002-interfaces-comptime-and-stdlib.md) · [ADR-0003](0003-declarative-gpu-and-unified-ui.md) · [ADR-0005](0005-library-extension-boundaries.md) · [ADR-0006](0006-syntax-convergence.md) · [ADR-0007](0007-general-purpose-completeness.md) · [std/README.md](../../std/README.md)

---

## 1. 背景与核心目标

Taut 已完成 38 关键词核心语法收敛（ADR-0006）与通用编程语言底座完备性（ADR-0007）。面向真实工程落地，需要一次性定型四个决定未来 5–10 年演进成本的架构边界：

1. **标准库长期稳定不剧烈重构**：汲取 Rust、Go、Zig、Swift、Python 五门主流语言标准库的成功与教训，锁定极简、正交、零破坏演进的 `std/` 边界。
2. **三大用户场景的独立生态仓库布局**：AI（含 Python/Node/C/C++/Rust/Zig 互操作与 GPU）、Web/服务端、桌面端（Native GUI + WebView 混合）与 2D/3D 游戏引擎，短期通过根 `[workspace]` 放在 `packages/` 下统一测试，长期可零改动拆分为独立公开或私有 Git 仓库。
3. **形式化验证与元编程贯穿全栈**：三大场景均直接从 L0/L1/L2 静态证明、`@mem.no_heap`、`@ffi.repr(C)`、`@evolve.migration`、`protocol` 与 `comptime`/`@derive` 中获得性能、安全与开发体验红利。
4. **工程效率与体积极致可控**：编译效率、验证效率、中间产物缓存、最终二进制体积和私有库包管理均作为一等架构指标约束。

---

## 2. 主流语言标准库对比与 Taut 稳定化设计原则

| 语言 | 标准库最大优势 | 历史演进痛点（Taut 必须规避） | Taut `std/` 吸收的设计原则 |
|---|---|---|---|
| **Rust** (`core`/`std`) | 接口极度正交（`Iterator`/`Drop`/`Read`/`Write`）、零成本抽象、`std` 极克制不臃肿、业务生态交给独立 crate | 异步运行时碎片化（`tokio`/`async-std` 割裂）、标准库缺少官方基础异步执行器契约 | 锁定正交核心接口（`Iterator`, `Drop`, `Eq/Ord/Hash/Display`, `ByteReader/ByteWriter`, `Writer`, `StateMachine`），同时在 `std/net/async_net.taut` 提供统一的轻量 OS Reactor `AsyncExecutor` 与 `Future[T]` 等待提示协议 |
| **Go** (`std`) | L1/L2 实用电池齐全（`os`/`net`/`time`/`encoding`/`crypto`/`testing`），10 年几乎零破坏性 API 改动 | `GOPRIVATE`/`GONOSUMDB`/`.netrc` 配置私有库体验繁琐、`replace` 污染模块、缺乏泛型容器早期历史包袱、GC 尾延迟 | 保留高内聚稳定 L1/L2 模块；包管理器原生支持 `[registries]`、`auth_env`、`~/.taut/credentials.toml`（0600）、工作区级 `[patch]`、传递依赖菱形冲突检测与 `private = true` 防误发 |
| **Zig** (`std`) | 显式控制分配与内存布局、`comptime` 零开销泛型与代码生成、C ABI 无缝互操作 | 标准库 API 在 0.x 期间频繁大改、缺少自动确定性资源释放（需大量手动 `defer`） | 保留 `@mem.no_heap` + `std/core/freestanding.taut` + `comptime` + `@ffi.repr(C)`；同时用 Perceus RC + `impl Drop` 自动管理 `File`/Socket/`Reactor`/`TlsStream`/`PgClient`/`SqliteDb` 句柄生命周期 |
| **Swift** (`Swift` + `Foundation`) | 值语义 + COW 原地复用极其直观、ARC + `weak` 无 GC 停顿 | `Swift` 标准库与历史 ObjC `Foundation` 双轨割裂、跨平台 Linux/Windows 体验不一致 | 纯 Taut 统一跨平台抽象（POSIX + Win32 `WSAPoll`/SRWLock），值语义 + Perceus COW + `Weak[T]` 一体化，无历史双轨包袱 |
| **Python** (`stdlib` + PyPI) | 生态极其庞大（尤其 AI/数据科学） | "Batteries included" 导致大量过期模块滞留标准库（`urllib`/`asyncore`/`optparse`），成为维护黑洞 | **严禁**将高频迭代的领域框架（Web 路由、ORM、GUI/WebView、游戏引擎、AI 训练框架）固化进冻结的 `std/`；一律抽离为可独立发版演进的 `packages/*` 生态库 |

### Taut `std/` 稳定性分级契约

- **冻结稳定层（`std/` — L0 / L1 / L2）**：遵循“只增不破（Additive-Only）”原则，保证业务代码长期零重构：
  - **L0 Core**：`std/core/{types,ops,iter,freestanding}.taut`
  - **L1 Data & Math**：`std/collections/*`, `std/math/*`, `std/random/*`, `std/text/*`, `std/regex/*`, `std/simd/*`
  - **L2 Platform & Async**：`std/os/*`, `std/time/*`, `std/encoding/*`, `std/crypto/*`, `std/sync/*`, `std/net/{reactor,async_net}.taut`, `std/log/*`, `std/testing/*`
  - **句柄统一契约**：所有 OS/网络/数据库句柄统一实现 `impl Drop`（内置 `AtomicInt` 幂等防二次关闭）与 `is_open()`，支持显式 `.close()` 与离开作用域自动释放双轨并用。
- **独立生态仓库层（`packages/*` — 短期 Monorepo `[workspace]`，长期可独立 Git 仓库）**：
  - `packages/taut-ai`（AI 算子、GPU/CPU 验证执行与 Python/DLPack/NumPy/多语言互操作）
  - `packages/taut-web`（Web 路由、中间件、类型安全契约、SQL 参数化与 Schema 演化验证）
  - `packages/taut-desktop`（Native GUI + WebView 混合应用外壳与形式化验证 IPC 桥）
  - `packages/taut-game`（2D/3D 游戏引擎核心：SIMD `@ffi.repr(C)` 数学、Generational ECS、`@mem.no_heap` 帧循环、碰撞与渲染图）
  - *注*：现有 `std/net/{http,ws,sse,tls}.taut`、`std/web/*`、`std/db/*`、`std/gpu/*`、`std/nn/*`、`std/ui/*` 作为兼容底座继续保留，新生态能力与面向场景的完整 API 均在独立包 `packages/*` 中演进，随时可通过 `git subtree split --prefix=packages/<name>` 拆成独立公开/私有仓库并用 `taut pkg` 引入。

---

## 3. 三大用户场景：形式化验证 + 元编程赋能矩阵

| 用户场景 | 核心生态包 & 互操作 | 形式化验证（L0 / L1 / L2）带来的独有收益 | 元编程（`comptime` / `@derive` / `@ffi.export`）带来的收益 |
|---|---|---|---|
| **1. AI 生态 & 多语言打通** | `packages/taut-ai`<br>Python C-API + **PEP 3118 `Py_buffer` + DLPack (`__dlpack__`)** 零拷贝互操作；C/C++/Rust/Zig/Node N-API 泛化互操作；Metal/CUDA/ROCm/Vulkan/WebGPU/TPU | 1. 编译期证明张量长度/维度/步长对齐（`requires len(x) == rows * cols`）<br>2. 静态消除内层算子越界检查（BCE）与除零检查（RMSNorm/Softmax 归一化分母 `> 0`）<br>3. `@gpu.graph` 静态验证缓冲区写独占性、无数据竞争与跨后端 FP32/BF16/FP64 语义一致性 | 1. `comptime` 按硬件 tile 尺寸/精度静态特化展开循环，零动态分发开销<br>2. `--export python,node,cpp,rust,zig` 从同一份 `@ffi.export` 源码自动生成带 `.pyi`/`.d.ts`/DLPack 零拷贝绑定与 `pyproject.toml` |
| **2. Web 与服务端开发** | `packages/taut-web`<br>Reactor `AsyncExecutor` + HTTP/1.1 + WS + SSE + TLS + SQLite/Postgres + Pool | 1. 细化类型（`Port`、`SafeRelPath`、业务正数约束）直接贯通到 SQL `CHECK` 与参数校验<br>2. `@evolve.migration` 静态证明数据库/状态 Schema 升级回滚无损（Roundtrip Soundness）<br>3. `protocol` 模型检验分布式状态机与幂等性<br>4. Perceus RC + RAII `Drop` 消除 GC 抖动与连接/FD 泄漏 | 1. `@derive(ToJson, FromJson, JsonSchema)` 零运行时反射编解码与契约推导<br>2. `comptime` 静态生成路由表、中间件管道与 OpenAPI/JSON Schema 元数据 |
| **3. 桌面（GUI + WebView）与 2D/3D 游戏引擎** | `packages/taut-desktop`<br>`packages/taut-game`<br>Native Metal/Vulkan + WKWebView/WebView2/WebKitGTK IPC 桥 | 1. **`@mem.no_heap` 静态证明帧循环零堆分配**（物理、碰撞、变换、相机更新零卡顿/零 GC 停顿）<br>2. `@ffi.repr(C)` 静态保证 `Vec2/Vec3/Vec4/Mat4/Quat`/Vertex/Uniform 与 GPU Shader 内存布局字节级对齐<br>3. Generational `Store` ECS 编译期+运行期杜绝悬空句柄/ABA<br>4. WebView <-> Native IPC 消息协议与 UI 状态机静态完备性验证 | 1. `comptime` 生成零开销 ECS 组件掩码、Shader 绑定布局与 WebView RPC 分发表<br>2. `@derive(ToJson, FromJson)` 自动派生 WebView <-> Native 强类型双向桥接协议 |

---

## 4. 包管理设计（全面超越 Go Modules，原生一等支持私有仓库）

| 能力维度 | Go (`go mod`) 痛点 | Taut (`taut pkg`) 方案 |
|---|---|---|
| **私有 Git 仓库作为库** | 需手工配 `GOPRIVATE`、`GONOSUMDB`、全局 `.netrc` 或 `git insteadOf` | 原生支持 `git@host:org/repo.git` / `ssh://` / HTTPS；通过 `auth_env`、`TAUT_GIT_TOKEN` 或 `~/.taut/credentials.toml`（`0600`）经 `-c http.extraHeader` 安全注入，**密钥永不写入 `taut.toml`、`taut.lock` 或 `.git/config`** |
| **私有注册表与防误发** | 缺少官方私有注册表协议与防误发守卫 | 支持 `[registries.<alias>]`、Bearer 鉴权（`taut pkg login/logout`、`serve --token`）以及 `private = true` / `publish_registries = [...]` 强守卫，杜绝私有库误发公共仓 |
| **传递依赖与冲突检测** | MVS 隐式升级，难察觉不兼容语义边界 | 完整递归传递依赖求解 + 数值 SemVer 比较（修复 `1.10.0 > 1.9.0`）+ 菱形不兼容约束 Fail-Closed 冲突报错 + 全图 SHA-256 `taut.lock` 校验 |
| **本地调试与 Monorepo** | `replace` 留在 `go.mod` 中易污染下游或引发警告 | `[workspace] members = [...]` 零配置多包联调 + 根/工作区级 `[patch.<dep>]` 传递覆盖（绝不污染下游消费者） |
| **离线/内网构建 & FFI 资产** | 伴生 C/Shader 资产打包支持弱 | `taut pkg vendor` + `taut pkg sync --offline` 支持完全断网内网 CI；自动打包 `.c/.h/.m/.metal/.wgsl/.cu/.glsl/.py/.ts` 伴生资产与 `include = [...]` |

---

## 5. 编译效率、验证效率与产物体积控制预算

1. **编译效率**：
   - 按包拆分多编译单元 LLVM IR（`split_by_package`），**连同 `-g` DWARF 调试构建在内**均启用 SHA-256 内容寻址 `.o` 增量缓存；
   - 未命中缓存的 IR 单元与伴生 `.c`/`.m` 源码采用 `std::thread::scope` 多核并行编译。
2. **验证效率**：
   - L0 区间/代数快速求解器拦截 >80% 简单义务（亚毫秒级），复杂义务通过线程局部持久化增量 Z3 进程 + 并行批次求解（`solve_batch_parallel`）；
   - 修复原每条 VC 未命中都全量重写 JSON 的 O(N²) 磁盘 I/O 瓶颈，改为批量脏标记 + 模块结束时单次原子落盘（`flush_vc_disk_cache`）。
3. **中间产物与目标产物体积控制**：
   - 非调试构建默认启用 `-ffunction-sections -fdata-sections` + 链接期死代码消除（macOS `-Wl,-dead_strip`、Linux/Windows `-Wl,--gc-sections`）；
   - 提供 `taut build --size`（`-Oz` + 关闭非调试调用栈元数据 + 死代码消除 + 符号剥离 `--strip`）与 `--report-size` 体积透明报告；
   - 提供 `taut cache status` / `taut cache gc --max-mb <N>` / `taut cache clean` 自动清理孤儿 `.tmp`/`.ll` 并按 LRU 严格控制 `.o` 与验证缓存磁盘配额。
