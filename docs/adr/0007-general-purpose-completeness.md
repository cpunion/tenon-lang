# ADR-0007：通用编程语言完备性收官（控制流、OS/压缩/时区、栈回溯、CFG 异步、RAII `Drop` / `Weak`、完整 C ABI 与增量/远程包管理）

- **状态**：已实现并定稿（Accepted — 2026-12-02）
- **关联文档**：[ADR-0001](0001-architecture-decisions.md) · [ADR-0002](0002-interfaces-comptime-and-stdlib.md) · [ADR-0004](0004-quote-refinements-and-state-machines.md) · [ADR-0006](0006-syntax-convergence.md)

---

## 1. 背景与目标

在完成语法收敛（ADR-0006）后，对 Taut 的通用系统/应用编程能力做全量缺口审计，系统性补齐了从语言机制、内存与资源管理、标准库、C FFI ABI 到工程构建与包生态的 7 项核心能力，使 Taut 成为无需妥协、可在 Cranelift JIT 与 LLVM 22 AOT（`-O2`/`-O3`）双后端保持零内存泄漏（`live_objects == 0`）与静态形式化验证的完整通用编程语言。

---

## 2. 七项核心能力总览

| 编号 | 能力域 | 核心实现 | 验证要点 |
|---|---|---|---|
| **1** | 通用 `for ... in` 迭代协议、运算符重载与可变闭包捕获 | `std/core/ops.taut` 新增 `Add`/`Sub`/`Mul`/`Div`/`Neg`/`Index`；`for x in iter` 统一接通任意 `Iterator`（`.next(inout self) -> Option[Item]`）并支持元组解构与 `break`/`continue`；引入 `TAG_CELL = 24`（`taut_cell_new`/`get`/`set`）实现跨闭包共享可变 `var` 捕获（含 `inout` 方法调用与 L0/L1 安全拓宽）。 | 验证器 + JIT + LLVM AOT `-O2`（`live_objects == 0`） |
| **2** | OS / 文件 / 网络 / 进程 / Windows Reactor / GZIP-Zlib / IANA 时区 | 新增 33 个跨平台运行时系统调用（流式 `File`、`read_dir`/元数据、`stderr`、`set_env`、直连 `sys_exec_args`+分离 `stderr`、UDP/DNS/Unix 域套接字、Windows `WSAPoll` Reactor、`time_unix_secs`/`time_local_offset_secs`）；新增纯 Taut 形式化验证 `std/encoding/compress.taut`（CRC32/Adler32/Deflate LZ77+Fixed+Dynamic Huffman/GZIP/Zlib）与 `std/time/time.taut` `TimeZone`/`ZonedDateTime`（IANA + 美欧夏令时）。 | 含真实 `/usr/bin/gzip` 双向互操作、`live_objects == 0` |
| **3** | `panic(msg)` 内建与零分配调用栈回溯 | 引入固定 256 帧零分配 TLS 调用栈（`taut_trace_push`/`pop`、`taut_rt_panic`、增强 `taut_rt_assert_fail`/`taut_rt_overflow_trap`，并支持 `<execinfo.h>` 原生回退）；JIT 通过 `JitExecState` 干净展开 Perceus RC（`live_objects == 0`），AOT 输出完整 `leaf -> middle -> main` 源码行号回溯并以退出码 101 退出。 | JIT 无泄漏展开 + AOT 完整调用栈 |
| **4** | CFG 级无栈 `async/await` 状态机 | 新增 `crates/taut-codegen/src/async_cfg.rs`，将任意嵌套 `while`/`for`/`if`/`match`/`break`/`continue`/早退 `return`/复合表达式多 `await`/短路逻辑 `&&`/`||` 降级为显式 CFG 基本块与带 Perceus `rc_mask` 的单一堆帧状态机；同时升级 `std/net/async_net.taut` 使 `async_accept` 直接在 `while` 循环内 `await`。 | JIT + AOT 挂起/恢复零泄漏 + `taut check std/net/async_net.taut` |
| **5** | 确定性 RAII `Drop` 接口与 `Weak[T]` 弱引用 | `std/core/ops.taut` 定义 `pub interface Drop { fn drop(inout self) }` 与 `impl[T] Weak[T]`；Perceus RC 在引用计数归零时先失效弱引用控制块再通过重入保护栈确定性调用 `Drop.drop`（覆盖具体/泛型 `record` 与 `enum`、容器内元素、早退与重赋值，并自动禁用 `Drop` 类型的栈提升/拆箱/不朽单例优化）；`TAG_WEAK = 25` 以全局控制块哈希表 + 零开销快路径原子计数器实现 `weak_new`/`weak_upgrade`/`weak_is_alive` 破除引用环。 | 含 `Mutex` 父子图破环测试，`live_objects == 0` |
| **6** | 完整 C FFI ABI（按值 `@ffi.repr(C)` 结构体与 C 回调指针） | 新增多架构 C ABI 结构体分类器（AAPCS64 HFA/16B 寄存器/间接 `sret`、SysV x86_64 双八字节寄存器对/`byval`/`sret`、Win64 ABI），全面支持 `extern "C"` 与 `@ffi.export` 按值收发任意 `@ffi.repr(C)` 结构体；新增 `c_fn_ptr(fn_name)` 内建，在 JIT 与 LLVM AOT 双后端合成 C ABI 回调跳板 `@__taut_ccb_<fn>`，支持真实 libc `qsort` 与按值结构体回调。 | 真实 `clang` C 源码互调 + libc `qsort`，`live_objects == 0` |
| **7** | 包级增量编译缓存与 HTTP/Git 远程包注册表 | LLVM AOT 新增按包（`file_packages`）拆分的多编译单元 IR 发射与 SHA-256 内容寻址 `.o` 增量缓存（覆盖包 IR 单元、C 运行时与伴生 `.c`/`.m` 源码，受 `TAUT_NO_CACHE=1`/`TAUT_NO_DISK_CACHE=1` 严格控制）；`taut pkg` 与 `taut-syntax` 统一支持 `http://`/`https://` 远程注册表（`publish`/`search`/`sync`/`serve`）、精确 `git rev` 检出、`import` 透明解析与 `taut.lock` SHA-256 Fail-Closed 校验。 | 多包增量缓存命中/失效精确断言 + 真实本地 HTTP 注册表与 Git 仓库端到端校验 |

---

## 3. 架构不变量

1. **Perceus 对象标签无冲突**：保留 `TAG_CELL = 24`、`TAG_WEAK = 25`（与 0..17 核心标签及 17..21 平坦列表标签严格隔离）。
2. **零成本快速路径**：未注册 `Drop` 或未创建 `Weak[T]` 时，`taut_rc_dec` / `taut_rc_free_slow` 仅执行单次分支检查，零锁零哈希开销；单线程 AOT 通过 `TAUT_TLS` 自动消除线程局部存储访问开销并保持 `lli` 兼容。
3. **Fail-Closed 安全边界**：`c_fn_ptr` 静态拒绝带捕获闭包/泛型/`async`/`inout` 函数（`E0801`）；远程包解包拒绝路径穿越并强制校验 SHA-256；`taut.lock` 校验覆盖已同步的 Git 与 HTTP 注册表包。
