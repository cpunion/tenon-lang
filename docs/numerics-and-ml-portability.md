# Taut 数值计算、神经网络与跨平台执行设计

**设计审阅稿 · 2026-11-30 · 基线 `029a369`。** 已确认的方向是由业务声明所需语义，由运行时选择满足条件的实现，设备固定留在部署和调试层。本轮已确认数值兼容、纯图执行和训练范围三项原则，见[设计决议](#decisions)。具体 API、数值参数和平台资格仍待整体定稿。代码块中注明「拟议」的名称和签名均可调整。[基线源码](https://github.com/taut-lang/taut/tree/029a36929693ec5f10619169aa38a748d4a447bf) · [已有 GPU 架构设计](adr/0003-declarative-gpu-and-unified-ui.md) · [库扩展边界](adr/0005-library-extension-boundaries.md)

**建议从同一套张量和算子契约出发。** 用户写 `matmul(a, b)`，库定义输入、乘积、累加和输出的语义。运行时在具体形状、布局和资源约束下选实现。训练在此基础上增加梯度、随机状态和提交点。分布式执行再增加参与者和通信约定。每增加一层，就有新的可观察结果要验收。

[现状](#baseline) · [工作负载](#workloads) · [数值契约](#numbers) · [张量与库边界](#tensor) · [执行与硬件](#execution) · [推理与训练](#learning) · [扩展与交换](#extensions) · [验收](#qualification) · [设计决议与待定项](#decisions)

<a id="baseline"></a>

## 1. 从 Taut 已有能力出发

| 现有入口 | 已有证据 | 设计要补齐的地方 |
| --- | --- | --- |
| 标量、数组与线性代数 | `std/math` 有整数、浮点、统计和定标小数。`std/gpu/tensor.taut` 有带维度精化的矩阵、N 维张量及部分广播、重排与矩阵运算。 | 统一类型提升、零长维度、视图、归约、复数与线性代数错误语义。现有维度类型和调用契约逐项做兼容评估。[标量库](../std/math/) · [张量库](../std/gpu/tensor.taut) |
| 宿主计算图 | 一、两层特定 Float32 图可经 JIT/AOT 使用 Metal、CUDA 或 CPU，有实际后端回执。`tensor2d_matmul` 的 Float32 路径与泛型 `tg_matmul` 的宽累加路径各有语义。宿主 `tg_qmatmul` 等仍显式报告未支持。 | 按算子、数值模式及形状选择等价实现。把支持的前向图形状、着色器导出和 CPU 参考实现分别登记。[宿主执行](gpu-bounded-execution.md) · [tg 算子](../std/gpu/tensor.taut) |
| 网络与训练 | `std/nn` 有统一 OOP 自动微分、静态维度契约 `Tensor[R, C]`、Linear、注意力、TransformerEncoderLayer、SGD、AdamW、混合精度层和 GradScaler。测试包括 MLP 有限差分、XOR 收敛、注意力反传与 FP16 梯度缩放。 | 将梯度规则与可替换的前向算子对齐，验证设备上的整步训练、恢复和跨 rank 行为。[已有训练测试](../std/nn/nn_test.taut) · [模块与优化器](../std/nn/module.taut) |
| 交换与部署 | 已有 DLTensor 结构和 FP16 list 包装、部分 SafeTensors、GGUF 读写，以及 Tile-IR、图导出和设备专用内核。 | 明确借用、同步、格式版本和执行语义；为可部署的算子子集提供覆盖清单。[DLPack 包装](../std/nn/dlpack.taut) · [SafeTensors](../std/nn/safetensors.taut) · [GGUF](../std/nn/gguf.taut) |

<a id="workloads"></a>

## 2. 四类用户分别需要什么

| 场景 | 用户真正关心的结果 | 对实现选择有影响的输入 |
| --- | --- | --- |
| 科学与工程计算 | 解是否收敛、残差是否合理、条件数是否放大误差；统计量、复数相位和单位是否符合约定。 | 小矩阵可能适合 CPU；大型规则矩阵、批量 FFT、稀疏迭代求解有不同的数据移动成本。 |
| 通用神经网络 | 卷积和池化的边界、归一化统计轴、embedding 重复索引的处理、激活和损失函数的稳定性。 | 图像 NCHW/NHWC 转换、序列变长、微小 batch 及流水线内数据是否已驻留。 |
| 推理服务与端侧推理 | 输出质量、首次响应、每个 token 的时延、吞吐、内存上限和模型装载时间。 | prefill 与 decode、量化权重、动态 batch、KV 缓存复用、主机往返。端侧另有功耗和离线执行约束。 |
| 训练与分布式训练 | 损失、参数和优化器状态的更新正确，重算或恢复后仍能解释差异。 | 前向、反向和通信的代价不同。还要预算激活、梯度、主权重、优化器状态、通信与临时工作区。 |

例如科学库的 `solve(A, b)` 可返回收敛状态和误差估计。推理的 top-k 一致率适合评估量化模型的质量，但无法验证分解求解器。训练要检查参数更新，前向误差通过只回答了其中一个问题。LAPACK 区分前向误差和后向误差，这也是为求解器单设验收标准的依据。[LAPACK 误差定义](https://www.netlib.org/lapack/lug/node75.html)

<a id="numbers"></a>

## 3. 数值契约决定哪些优化合法

建议每个标准算子发布可检查的默认语义。多数业务调用使用默认值。只有确有算法需求时，才在调用点覆盖允许的选项。库版本应能标识默认规则的变化。

| 契约项 | 建议规则与判例 |
| --- | --- |
| 类型提升与转换 | 提升规则由操作数的类型确定，在各设备上共用。标量字面量在目标类型可表示时按上下文解释。无损共同类型不存在或有符号性含糊时要求显式转换。布尔、整数、浮点、复数、定标小数和量化存储分别定义规则。发布每对类型和每类运算的静态用例。 |
| 整数与索引 | 算术按 Taut 对应标量的已定义语义处理。明确检查、回绕和饱和的调用入口。形状乘积、字节偏移、步长和分配大小做受检宽整数运算，再转换为设备索引宽度。包含 32 位目标和刚超过界限的负例。 |
| 浮点算术 | 区分存储类型、乘法输入有效精度、乘积舍入、累加类型和最终转换。明确是否允许 FMA、重排和分块归约，以及 NaN、无穷、带符号零和次正规数的行为。严格算术下，更宽的中间类型也可能改变结果。 |
| 归约与数学函数 | `sum`、点积、argmax、scan 和 scatter 指定轴、累加类型、并列或重复索引规则及空输入语义。对 exp、log、sin 等按函数和适用域公布误差要求；除法、极值、排序、等值比较各自定义 NaN 行为。 |
| 复数、线性代数与 FFT | 区分转置与共轭转置，明确复数点积约定。FFT 指定变换轴、正反方向、归一化、实数半谱和奇数长度。分解与求解报告奇异、非正定或未收敛；特征向量按子空间或残差验证，允许符号或相位自由度。 |
| 低精度与量化 | BF16、FP16、TF32 运算模式、不同 FP8 编码和定点打包各自有描述。量化记录 scale、zero point、轴或分组、舍入、饱和、打包次序和尾块有效长度。权重、激活、乘积、累加和反量化可使用不同类型。 |

**新 matmul 的默认值提案。** 两个同类型稠密输入时，建议 Float16/BFloat16 输入按各自格式读取，乘法前升到 Float32、以 Float32 累加，默认写回输入类型；Float32 和 Float64 暂按其本身精度乘加与输出。默认保留完整输入有效位数。普通并行 matmul 的契约可允许规定范围内的归约树和 FMA；确定性重放另固定算法，要求等同逐项乘再加时还需指定分离舍入。每个优化配置都要有可验的输入域和误差条款。混合 dtype 先走类型提升；无已定义组合时提示显式转换。既有两个 matmul 分配独立的算子版本和参考实现，旧调用点继续绑定原版本。

**两个能区分实现的输入。** 在 `2²⁴ + lane` 处先转 Float64 再减基数，四个 lane 应得 `[0,1,2,3]`；提前转 Float32 会得到 `[0,0,2,4]`。另一个例子是 `[2²⁴,1,-2²⁴] · [1,1,1]`，顺序 Float32 累加得 0，顺序 Float64 累加后写回 Float32 得 1。运行时要为声明的契约选实现，不能单凭输入和输出都是 Float32 合并这两种调用。StableHLO 的点积算法描述也分别考虑输入精度和累加类型。PyTorch 记录了 TF32 和低精度归约对结果的影响。[Taut 回归](../tests/gpu/differential.py) · [StableHLO dot_general](https://openxla.org/stablehlo/spec#dot_general) · [PyTorch 数值精度](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html)

编制本稿时，用基线 JIT 和 LLVM AOT（O2）复测了第二个输入：两条宿主 API 分别通过 `tensor2d_matmul == 0`、`tg_matmul == 1` 的断言。另在两端复跑了仓库的 1×1 Float64 图，减去基数后均返回 1。神经网络基线套件五项通过，覆盖范围见第 1 节。[Float64 图用例](../tests/gpu/binary64_graph.taut) · [NN 套件](../std/nn/nn_test.taut)

**可复现性单独声明。** 建议区分“符合算子误差契约”“在同设备、相同构建和执行计划下重复可得同一结果”“指定输入域和后端集合内逐位一致”。最后一项需要固定归约树、FMA 边界、舍入和特殊值规则，逐位范围还应说明是否包括 NaN 载荷。宽松策略可以允许张量核、近似数学或并行重排，但应列出具体许可。实测通过的误差范围记为验证数据；需要数学保证的上界还要有输入前提和论证。[Array API 类型提升规范](https://data-apis.org/array-api/2024.12/API_specification/type_promotion.html) · [cuBLAS 可复现性范围](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility) · [ONNX QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html)

**当用户只知道需要多准。** 领域 API 应允许直接表达可验证的目标。拟议的 `solve(a, b, residual_rtol = 1e-8, max_iterations = 500)?` 可以先用较低精度分解、用更高精度验算并迭代改进，返回实际残差、迭代次数和收敛状态。若调用者要求解本身的相对误差，还需条件估计或误差界。图上多个算子的局部容差不能直接充当整个模型的输出误差保证；若只有统计验证，应标出适用数据集、形状和测得的误差。对必须有界的请求，证据不足的实现不进入候选。

<a id="tensor"></a>

## 4. 一套张量语义承载多种库

建议把用户可见的逻辑张量与实现使用的物理缓冲区分开。逻辑描述含 dtype、rank、shape 和轴约定。视图描述增加 offset、stride、别名和可写性。后端持有物理内存、对齐、内存域、就绪事件及可选的分片描述。普通函数接收逻辑张量，布局、拷贝与放置通过库接口和执行回执暴露。

- **形状与索引。** 静态维度用精化关系证明，符号维度保留相等、整除、广播等条件，运行期输入在首次绑定时检查。定义 rank-0 标量、零长轴、大小为 1 的广播、负轴和越界。建议空 sum 返回加法单位元；空 mean、无初值的空 max 明确报定义域错误。既有要求正维度的算子按原签名迁移。
- **值语义与互操作。** 转置和切片可产生非连续视图，reshape 在保持顺序且布局允许时共享存储。广播的零步长视图可能把多个逻辑元素映射到同一地址；写入前需独占且有独立写位置，或显式物化。异步内核完成前固定底层缓冲，COW、释放和跨流读写遵守完成事件。ABI 明确 stride 的单位和首元素字节偏移。
- **不同张量表示。** 稠密、ragged、CSR/COO、分块稀疏和量化块各自携带验证条件，如 row offsets 单调、最后一个 offset 等于有效元素数、重复坐标的合并规则。算子声明能接收的表示。可能超出内存预算的隐式稠密化应在规划时报告。
- **库分层。** 标量与统计提供稳定累加、方差及随机分布。数组层提供逐元素、切片、广播、归约和排序。线性代数、FFT、稀疏与迭代求解在其上定义领域契约。NN 层组合卷积、归一化、注意力、损失与模块；训练层再管理参数树、梯度和优化器。厂商 BLAS、FFT、图编译器和手写内核都作为可选实现接入。布局重排和临时空间计入成本。[oneDNN 布局传播](https://uxlfoundation.github.io/oneDNN/v3.10/page_memory_format_propagation_cpp.html)

```taut,ignore
// 拟议的用户代码。科学计算由调用者选择确有必要的约束。
let x = solve(a, b)?
let r = norm(matvec(a, x) - b)
let totals = matmul(samples, weights, accumulate = Float64)
```

`solve` 的诊断应能定位批次、失败的分解及容许误差。验收使用独立计算的尺度化残差，例如 `‖Ax-b‖/(‖A‖‖x‖+‖b‖)`，零分母单独处理。病态问题还要评估条件数及前向误差；一个很小的残差不足以判断解有多少有效数字。

<a id="execution"></a>

## 5. 执行计划按能力选择，并解释选择

业务默认写普通函数；部署方可请求计划和回执。下例中的 `score` 是一个纯计算图。选项沿用普通库记录和命名参数；API 名称供审阅。

```taut,ignore
// 拟议。开发机和服务运行同一份 score。
let y = score(input, weights)

// 服务启动时规划，热路径复用。输入已在上游提供的设备缓冲区。
let p = plan(score, input_spec, weights_spec,
             placement = keep_on(input), goal = LowLatency)?
let run = p.execute(input, weights)?
let output = run.output
```

1. **验证请求。** 检查数据类型、shape、索引、量化参数、输入长度和算子定义域。可静态证明的关系保留至 MIR/图 IR；动态条件变成可定位的入口检查。错误输入即返回错误。
2. **筛选实现。** 每个候选声明能处理的算子或子图、数值契约、前向/反向、布局、对齐、尺寸范围、内存、原子操作和同步要求。与实际设备、驱动及后端能力求交。原始 `@gpu.kernel` 还需满足调度网格、索引及屏障的既有检查。对无法表达 Float64 的便携着色器，保留当前导出诊断；具备 CPU 语义的高层纯图可另选 CPU。[有界内核契约](gpu-bounded-execution.md) · [Vulkan 浮点能力](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceFloatControlsProperties.html) · [WGSL 浮点规则](https://www.w3.org/TR/WGSL/#floating-point-evaluation)
3. **规划整图。** 可使用厂商融合、Tile-IR、多个设备阶段或 CPU 实现。候选必须保留每个可观察的中间舍入、异常、随机数和别名语义。估价包括编译、上传、重排、临时空间、同步和回读；跨后端切分先计价再选。可比较预热后的延迟、吞吐或峰值内存。硬性内存预算参与筛选，目标延迟只用于排序，除非部署环境另有可兑现的时限保证。[ONNX Runtime 图分区](https://onnxruntime.ai/docs/reference/high-level-design.html)
4. **运行和回执。** 记录每一阶段的实际后端、设备、有效计算及累加类型、命中或拒绝原因、拷贝方向和字节数、工作区、融合及编译缓存情况。异步执行区分提交成功、设备完成和结果可读，错误归到相应算子。缓存键包括算子与数值规则版本、形状约束、布局、设备能力、驱动和编译选项；输入超出已验证范围时重新规划或报告原因。
5. **失败与恢复。** 能力不足发生在执行前：纯图有等价候选且满足放置约束即可选择，包括 CPU。所有候选失败时说明首个冲突，例如“节点 7 的点积要求 Float64 累加，现有实现仅支持 Float32；输入禁止主机回传”。设备失联、OOM 或部分执行后的错误单独报告。仅当输入仍有效且可确认尚无可见提交，或具有完整回滚点时才能重试。KV 写入、随机状态推进、优化器更新和 collective 都要有可识别的提交边界。

举例：同一个 `totals` 调用要求 Float64 累加。CPU-only 的 CI 可以选参考实现；在本机 Metal 着色器无法表达该模式时，可选择等价 CPU 路径并记录原因；在 CUDA 机器上只有具体库或内核声明并通过该模式及形状的验证，才是候选。若输入只能驻留在无合格实现的设备上，应在派发前报告“节点 totals：累加精度与驻留要求无法同时满足”。在两个都满足的设备间，用本次形状和数据位置选择，而不把某个厂商写入模型。

**设备选择保留给真正有部署约束的用户。** 原有 `CpuOnly` 可在兼容层映射为主机放置，`RequireGpu` 可映射为候选设备集合限于 GPU，`AllowCpuFallback` 沿用现有行为。普通纯图调用默认在符合数值和放置约束的实现之间自动选择。设备固定、禁止拷贝和使用特定队列仍有调试、互操作和隔离价值。显式允许近似计算必须另外传入数值选项。

### 平台差异和资格证据

| 平台或接口 | 规划器要查询或验证什么 | 仓库基线证据和仍需验证的部分 |
| --- | --- | --- |
| x86-64 / Arm64 CPU | SIMD 指令集、FMA、线程数、BLAS 算法、对齐、NUMA 与线程池。小问题可用标量或单线程。 | JIT/AOT 标量和样例图可执行。供应商 BLAS、跨指令集归约及多线程可复现性需单独验收。 |
| Apple Metal / MPS | 设备族、数据类型、次正规数行为、线程组内存、共享或独立缓冲、命令缓冲提交成本。统一内存仍有同步与布局成本。 | M4 Max 有前向图和部分稠密阶段读回。相同硬件上的 Metal BF16 和当前 WebGPU BF16 路径能力不同。 |
| NVIDIA CUDA；AMD HIP/ROCm | 分别查询架构、库版本、张量指令精度模式、子组宽度、工作区和流。对齐、形状和 epilogue 会改变候选算法。 | T4、L4、Blackwell 有指定 MLP 记录。AMD 有一次 FP16 GEMM 与 CPU 对照及四架构 HIPRTC 检查，后续建流超时；待集中复测稠密前向和训练。 |
| Vulkan / WebGPU | 对适配器协商可选精度、缓冲布局、绑定上限、工作组和子组能力。Web 还需处理设备丢失、异步映射和回读。 | 有 MoltenVK、Apple 上的 WebGPU 及 Linux 软件执行记录。桌面或移动设备上的具体适配器、驱动和功耗模式分别采样。 |
| TPU / NPU / 图委托 | 图编译支持的算子集合、形状特化、布局和量化约束、静态内存、编译成本以及子图进出设备的次数。 | StableHLO 经 IREE CPU 的执行可检验导出子集；实机 TPU 和端侧 NPU 按编译产物、实际委托、逐元素读回分别登记。 |
| Wasm / 移动与裸机 | SIMD、线程与内存限制、字节序、ABI、32 位索引和数学库；在没有加速器时仍可协商 CPU 子集。 | Node/Wasm、QEMU RISC-V 和 Cortex-M 已有各自范围内的算术或启动样例。Android/Windows 的对象格式检查与端侧数值、能耗实测分别记录。 |

资格表的索引应是「版本 × 算子/子图 × 数值模式 × 形状/布局 × 执行路径」。分别标记静态导出、软件执行、实机数值、实机性能；推理和反向各有记录。没有实机时先做 CPU 参考和软件执行，把待验证用例集中到一次设备会话。[现有跨目标记录](cross-target-semantics.md) · [云 GPU 原始记录](../benchmarks/gpu/hosted_mlp/qualification/)

<a id="learning"></a>

## 6. 推理、训练和分布式的附加契约

### 推理与模型部署

- **算子语义。** 卷积声明轴、padding、stride、dilation、groups。Softmax 和交叉熵规定计算轴、稳定化、全掩码行和空序列的行为。LayerNorm、RMSNorm 明确统计维度、方差定义和 epsilon 位置。注意力声明 Q/K/V 的轴、GQA/MQA 的头映射、位置偏移、因果遮罩及缓存布局。只有契约相符的融合实现可以接管。
- **量化推理。** 区分权重量化、激活量化、校准与运行时动态缩放。区分块格式、通道缩放、零点、异常值与不足一块时的尾部。既要测整数编码、独立解包和反量化的值，也要测量化模型相对浮点基线的任务质量。合并 QKV 或重新打包权重时记录布局与格式版本。
- **有状态服务。** 在请求级记录 prefill 和 decode，按序列隔离 KV 缓存、采样随机键及取消状态。批次重排保持请求身份和位置。一次 decode 验证成功后提交缓存长度；失败或取消后，重试从最近的已提交长度恢复。性能分别报告首 token 时延、后续 token 间隔、不同并发下的吞吐和内存峰值。

### 自动微分、混合精度和可恢复训练

建议初期以反向模式 VJP 覆盖训练核心算子。算子注册时声明可微输入、梯度 dtype、需要保存的值、重算条件和别名规则。广播的梯度须沿广播轴求和，重复 embedding 索引须累加。带最大值并列点、ReLU 零点和复数共轭的算子要有梯度约定。前向可执行但缺少梯度规则时，构建训练图应定位首个缺失节点。JVP、高阶导数和稀疏梯度可独立标记支持程度。[Taut 反向 autograd](../std/nn/autograd.taut) · [PyTorch 算子与梯度注册](https://docs.pytorch.org/docs/main/library.html)

```taut,ignore
// 拟议。policy 由训练入口传入，网络层可以复用同一个 forward。
let step_key = split_step_key(seed, global_step)
let (loss_value, grads) = value_and_grad(loss, params, batch, step_key, policy)?
let update = optimizer.try_step(params, optimizer_state, grads, scaler)?
```

建议让训练策略显式区分前向权重和激活、归约、梯度桶、主权重、优化器状态的精度。FP16、BF16 的动态范围不同，loss scaling 的需要取决于算子和数据。梯度累积跨微批应共享该步的缩放因子，在更新边界统一 unscale、检查有限性、裁剪并执行更新。出现 Inf/NaN 时跳过此次参数和动量更新，按策略更新 scaler，并分别记录「已消费的 batch」和「已提交的优化步」。BatchNorm 的训练统计、dropout 开关、权重共享和 train/eval 模式都是可观察状态。[Taut GradScaler](../std/nn/module.taut) · [PyTorch AMP 梯度累积与 unscale](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

**数据管线。** 样本标识、打乱、分桶、变长序列的有效长度及缺失/尾批策略都是训练输入。预取、页锁定、异步上传和双缓冲应受内存预算约束。可重放运行记录采样器版本、epoch 和已提交批游标；工作线程数改变时需要说明顺序是否保持。对 `mean loss` 应传递有效样本或 token 计数，避免掩码和填充改变梯度权重。

**随机数和检查点。** 数据打乱、初始化、dropout 和采样使用可区分的随机流。提议由根键、逻辑步骤、样本和算子位置派生子键，公开算法版本；只有承诺跨分片一致的算子才按全局元素坐标生成相同掩码。相同键的 checkpoint 重算应复用原掩码，正常下一步应推进。检查点用同一版本提交参数、优化器槽、scaler、随机状态、数据游标和分片/拓扑描述。恢复时检查 schema、dtype 和已提交步号，变更世界大小需有明确的重分片策略。[JAX 显式随机键](https://docs.jax.dev/en/latest/random-numbers.html)

### 多设备与集体通信

逻辑全局张量、设备 mesh、分区轴和复制策略建议作为库对象。先覆盖数据并行，再考虑张量、流水和专家并行。计划同时表示计算、搬运、collective 和完成依赖。all-reduce、all-gather、reduce-scatter 的参与组、调用顺序、元素数、dtype 和归约语义必须在派发前一致。非整除分片要定义 padding 与有效计数，不同 rank 的最后一批大小不同时，用全局样本数加权梯度。显式传输可以重叠计算，但消费端必须等待对应事件。[JAX 分片数组](https://docs.jax.dev/en/latest/sharded-computation.html) · [NCCL collective 参与约定](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

任一 rank 发现梯度溢出，全组应就跳步达成一致。一个 rank 的设备丢失时，由组协调停止、重建或从共同检查点恢复。单 rank 私下切 CPU 并继续下一次 collective 会破坏顺序。测试至少比较单设备与两分片的全局梯度、一次超时、一次单 rank 溢出，以及恢复后的参数和步号。

<a id="extensions"></a>

## 7. 算子作者、图捕获和生态互操作

**注册一个算子。** 建议库作者提交带版本的算子描述、shape/dtype 推导、数值与副作用契约，并给出 CPU 参考或独立测试判据。可按需注册 VJP/JVP、CPU SIMD、设备内核和子图融合。每个实现分别说明支持的输入域、确定性、工作区和输出别名。编译器按现有接口、记录和元编程能力读取这些描述；库作者不能用一个属性自行颁发“无数据竞争”或“满足误差上界”的证明。[Taut 扩展机制](adr/0005-library-extension-boundaries.md) · [PyTorch 自定义算子注册](https://docs.pytorch.org/tutorials/advanced/python_custom_ops_registrations.html)

以 RMSNorm 为例：设最后一轴宽 K，定义 `y = x * rsqrt(mean(x*x) + eps) * weight`。描述应写清 K 的合法范围、weight 长度、epsilon、归约精度、rsqrt 误差和输出 dtype。CPU 参考、厂商实现及 Tile-IR 运行同一组小幅值、奇数 K、非连续输入与尾部用例。只有宣称支持反向的实现才参与训练选型，前向路径也可搭配已经验证且兼容其保存值的独立反向实现。添加新后端通常只需新增实现与资格记录；算子语义有变化时发布新的版本。

**即时执行和图编译共享算子定义。** 调试时可逐算子执行和读取检查点；编译时只捕获已声明的纯计算或带显式顺序依赖的操作。数据相关分支保留其语义，暂不支持的控制流形成可见的分段边界。训练图需携带保存值、别名和随机键；推理图可冻结参数并折叠常量。动态 batch 或序列长度宜用形状范围与运行期 guard，跟踪重编译次数。TensorFlow 的 tracing 和 retracing 经验说明，区分输入值与输入签名会影响真实冷启动成本。[TensorFlow 函数与 tracing](https://www.tensorflow.org/guide/function)

| 交换边界 | 建议支持的最小契约 |
| --- | --- |
| Python / C / Rust / 其他运行时 | 用描述符交换 dtype、device、shape、strides、byte offset、可写性、所有者及释放回调。零拷贝前核对布局、生命周期与生产者/消费者流。拒绝不允许的隐式复制，异步销毁等最后一个消费者完成。[DLPack Python 规范](https://dmlc.github.io/dlpack/latest/python_spec.html) |
| 模型、图与权重 | 为 ONNX opset 或 StableHLO 版本列出可导入/导出的算子子集、动态形状和数值属性。未知算子或缺失量化元数据指到节点返回错误。SafeTensors、GGUF 只承载其格式描述的信息；加载后核对权重名称、轴、字节范围和量化块。用独立框架做来回转换与中间层数值比对。[StableHLO 规范](https://openxla.org/stablehlo/spec) · [ONNX 量化算子](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) |
| 现有科学库 | 通过适配器接入 BLAS/LAPACK、FFT 与稀疏求解库；明确调用约定、复数表示、行/列主序、线程池、workspace、错误码和索引宽度。基本 API 可借鉴 NumPy 的 FFT 归一化和 SciPy 的稀疏格式，保留 Taut 类型与错误处理。[NumPy FFT](https://numpy.org/doc/stable/reference/routines.fft.html) · [SciPy 稀疏数组](https://docs.scipy.org/doc/scipy/reference/sparse.html) |

<a id="qualification"></a>

## 8. 如何判定同一程序在不同平台上可交付

每条资格记录应固定源码和算子版本、设备和驱动、形状/布局、数值选项、执行回执、参照算法、误差判据、样本及测试方式。下表给出建议验收条件，作为后续开发的输入。

| 用例族 | 正例、负例与判据 |
| --- | --- |
| 标量、类型和布局 | 半 ULP 邻域、2²⁴ 抵消、次正规数、正负零、NaN/Inf、越界转换、空张量、奇数 K、非对齐尾部、转置/广播视图。位级契约按位验，误差契约以 ULP 或绝对/相对误差验。独立检查特殊值和缓冲区哨兵。 |
| 稠密、稀疏与频域 | 点积用独立高精度或精确累加作判据。良态与病态矩阵分别检查分解残差和求解诊断；FFT 用小规模直接 DFT 及往返测试；稀疏测试含重复坐标和空行，验证预算不足时的诊断。 |
| NN 前向和量化 | 检查归一化、掩码、注意力、卷积、权重解包和融合边界的中间元素。真实模型覆盖多个输入、形状和 batch，比较逐层误差、输出分布以及任务相关质量；分类边界或近似并列单独解释。 |
| 梯度、训练与恢复 | 平滑点用高精度有限差分或方向导数，非光滑点按约定验，分别检查梯度累积、单步参数与优化器状态。固定数据验证短程收敛、随机重算、溢出跳步、分布式归约和 checkpoint 中断恢复。 |
| 运行时与回退 | 强制缺失某种 dtype、梯度、内存、网络参与者或设备功能，检查错误位置与各阶段回执。禁止拷贝时应拒绝需要回传的计划。设备丢失后不重复已提交的更新；主机可见性、COW 别名和对象寿命均有正反用例。 |
| 硬件效率 | 在数值验收通过后比较标量/向量 CPU、厂商库、原生内核、生成与融合路径。分别测冷启动、预热、端到端 p50/p95/p99、吞吐、峰值内存、设备时间、传输量及同步次数。训练记录样本/秒和达到目标质量的时间，推理记录首 token 和后续 token；只有实测硬件计数器才报告占用率或实际带宽。 |

误差验收可按元素使用 `abs(actual-reference) <= atol + rtol * abs(reference)`，阈值由算子、dtype、输入域和问题规模决定。参考值接近零时要有绝对误差；范数、最大误差与误差分布各自揭示不同问题。数值库还应验证恒等变换、置换或缩放等性质；同一代码生成器产出的两个后端若犯相同的错，需要独立判据才能发现。

已有数据展示了成本模型的必要性：M4 Max 一层 Float32 MLP、宽度 64 的预热端到端中位数为 CPU 0.144 ms、Metal 0.447 ms；宽度 128 时为 CPU 1.396 ms、Metal 0.589 ms。这是指定设备和尺寸上的历史样本。新默认策略应在多形状、多运行顺序、多个独立进程上比较配对差，披露样本量、分布与回退；云机集中跑同一批可复现工件，以回执确认加载了预期内核。[测量方法与原始记录](cross-target-semantics.md#hardware-efficiency)

### 整体定稿后的交付进展（2026-12-01 更新）

| 顺序 | 最小可验收交付 | 当前落地与本机验证状态（macOS Arm64 / Apple M4 Max） |
| --- | --- | --- |
| 1 · 公共语义 | 发布 dtype/提升表、视图和错误模型，确定 matmul、reduce、cast 的数值契约。完成 CPU JIT/AOT 的独立判据，锁定既有两类 matmul 的行为。 | **已完成并验收**：`std/math/numerics.taut` 落地 `DTypeKind`、`promote_dtype`、`checked_numel`、`approx_eq_tol`、`matmul_f32_contract`（`StrictFloat32 == 0.0` vs `WideFloat64 == 1.0` 对 `2²⁴` 抵消用例独立判据）、`reduce_sum_f64_kahan` / 空均值域错误，两端 JIT 与 LLVM AOT `-O2` 均通过。 |
| 2 · 数值、推理与调度 | 给稠密、归约、归一化、广播与量化示例接上计划和回执，比较 CPU、Metal、CUDA，并走通缺能力和禁止回传的负例。建立科学计算的 solve/FFT 参考子集。 | **核心子集已完成并验收**：`std/math/numerics.taut` 落地 `DeviceCap`/`PlacementPolicy`/`OpRequirement`/`ExecutionPlan`/`StageReceipt`/`plan_graph`（含 `metal0 -> cpu0` 回退回执与 `forbid_host_copy` 派发前拒绝负例）；`std/math/linalg.taut` 落地带部分主元与迭代改进的 `lu_solve`、`cholesky_solve` 及 LAPACK 尺度化残差；`std/math/fft.taut` 落地 `dft_reference`、`fft_radix2` 与 Parseval 能量验收。物理 CUDA / 远端云 GPU 对比受限于本机硬件。 |
| 3 · 单机训练与库扩展 | 第三方提供一个 RMSNorm 实现及其梯度；独立验证梯度、混合精度一步更新、重算和检查点。模型与 DLPack 互操作分别验证数值和释放时机。 | **已完成并验收**：`std/nn/train.taut` 落地 `OpRegistration`、`rmsnorm_forward`、`rmsnorm_vjp`（奇数 `K=5` 小幅值中心有限差分独立验证 `dx`/`dw`）、无状态 `split_step_key` 与激活重算、`rmsnorm_amp_train_step`（注入 Inf 溢出跳步不改权重并折半 scale）、`checkpoint_save`/`checkpoint_validate_restore`；`std/nn/interop.taut` 落地 DLPack 零拷贝布局/广播零步长写保护/跨流同步/消费者计数释放验证、SafeTensors 编解码往返与 ONNX opset/量化元数据校验。 |
| 4 · 跨设备与长尾平台 | 两设备数据并行和一次通信故障恢复。利用同一套工件集中验证 AMD、非 Apple Vulkan、TPU/NPU 等平台；逐路径发布实机结果，再讨论默认启用。 | **本机模拟闭环已完成，长尾硬件待物理设备会话**：`std/nn/train.taut` 落地 `dp_allreduce_weighted`（两 rank 非等长微批加权归约与单设备一致、单 rank 溢出全组跳步共识 `AllRanksSkipOverflow`、单 rank 失联协调中止恢复 `GroupAbortRecover`）。物理 AMD ROCm、非 Apple Vulkan、实机 TPU/NPU 以及原生 Windows/Android 实机数值与性能采样因本机仅具 Apple M4 Max 而明确标记为硬件门控待测项。 |

<a id="decisions"></a>

### 本轮确认的设计原则

| 议题 | 已确认 | 整体定稿前仍需明确 |
| --- | --- | --- |
| 数值兼容 | 既有 `tensor2d_matmul` 与 `tg_matmul` 各自保留已发布的累加语义。新算子公开输入、乘积、累加、输出和舍入规则。降低约定精度或采用超出契约的近似须由调用者显式许可。逐位一致须声明适用范围。 | 新算子的类型提升表，各模式允许的 FMA 与归约顺序，以及每种输入域的误差判据。第 3 节的默认值是候选方案。 |
| 执行与失败 | 普通纯图按数值、内存、驻留和传输约束选择合格实现。输入错误直接报错。执行前能力不足可重选；执行中失败仅在尚无可见提交或可完整回滚时重试。实际路径可查询。 | 普通调用怎样低成本取得逐阶段回执，异步完成与提交点怎样呈现，部署选项如何映射到新 API。 |
| 训练与验证顺序 | 首批验收稠密张量、反向 VJP、显式随机状态和单设备完整训练步，随后验证数据并行。前向、反向与整步恢复分别验收。 | 首批承诺哪些算子、形状和设备，各项承诺需要哪些参考值和实机证据。复数、稀疏、量化训练和 NPU 各自登记支持范围。 |
