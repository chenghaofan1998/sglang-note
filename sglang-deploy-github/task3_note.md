# 第 3 章 GPU 入门 学习笔记

本笔记对应Datawhale[sglang课程 第 3 章 GPU 入门](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC3%E7%AB%A0_GPU%E5%85%A5%E9%97%A8.md)，内容结合本章节学习，以及我以前的，关于 GPU 架构、执行模型、显存层次与推理优化的笔记，进行整理，并搜索其他型号机器的一些信息作为补充。

## 一、GPU 为什么适合 AI

- **CPU 优化低延迟**：核心少而复杂，大量晶体管用于分支预测、控制逻辑和缓存，适合串行、分支密集的任务。
- **GPU 优化吞吐量**：拥有大量简单的 ALU（CUDA Core），控制逻辑很少；通过大量线程 / Warp 快速切换隐藏访存延迟，适合大规模同质并行计算。
- LLM 的核心计算——线性层 `Y = XW`、Attention 的 `QKᵀ`、`softmax · V` 以及反向传播中的梯度计算——本质都是矩阵乘加，分支少、并行度高，正好适合 GPU。
- GPU 负责并行计算，CPU 负责调度、启动 Kernel 和输入准备；好的 GPU 也需要好的 CPU 配合才能发挥作用。

| 维度 | CPU | GPU |
|---|---|---|
| 设计目标 | 低延迟，单任务最快 | 高吞吐，整体最快 |
| 核心特点 | 少而复杂 | 多而简单 |
| 晶体管用途 | 控制、缓存为主 | ALU 为主 |
| 适合任务 | 复杂逻辑、分支预测 | 大量重复的乘加运算 |

![CPU 与 GPU 的结构对比](images/ch3-cpu-vs-gpu.png)

*图源：[DataWhale《第 3 章 GPU 入门》][ch3]*

## 二、显卡的构成与 A100 架构

### 2.1 显卡组成

一张显卡主要由 GPU 核心、HBM 显存、NVLink 接口和 PCIe 接口等组成：

- **HBM**：片外显存，负责存储模型权重、KV Cache、激活值和中间结果，通过硅中介层与 GPU 裸片连接。
- **NVLink / NVSwitch**：用于 GPU 之间的高速互联；NVSwitch 提供全连接交换，减少点对点拓扑的不均衡。
- **PCIe**：GPU 与 CPU、主机内存之间的通信通道。

![A100 80GB PCIe PCB 正面，标注 GPU 核心、HBM、PCIe 金手指与 NVLink 桥接接口](images/ch3-a100-pcb.svg)

*图：A100 80GB PCIe 拆除散热器后的 PCB 正面（摄影：Stas Bekman，2022；图源：[DataWhale《第 3 章 GPU 入门》][ch3]）*

### 2.2 GPU 内部层次

以 A100（GA100 / Ampere）为例，GPU 芯片内部按 **GPC → TPC → SM → CUDA Core / Tensor Core** 组织：

```text
GPU 芯片
├── GPC（Graphics Processing Cluster）
│   ├── TPC（Texture Processing Cluster）
│   │   ├── SM（Streaming Multiprocessor，基本调度单元）
│   │   │   ├── CUDA Core × N      执行 FP32 / INT32 运算
│   │   │   ├── Tensor Core × M    执行矩阵乘加（MMA）
│   │   │   ├── SFU               执行 sin / cos / exp 等超越函数
│   │   │   ├── Register File     寄存器堆（速度最快的存储）
│   │   │   ├── Shared Memory     片上共享内存（按 Block 分配）
│   │   │   └── L1 Cache
│   │   └── SM ...
│   └── TPC ...
├── GPC ...
├── L2 Cache（所有 SM 共享）
└── Memory Controller → HBM（显存）
```

- 完整 GA100 设计为 8 个 GPC、128 个 SM；A100 PCIe 80GB 屏蔽了部分有缺陷的单元，最终启用 **7 个 GPC、54 个 TPC、108 个 SM**。
- 每个 SM 有 64 个 FP32 + 64 个 INT32 CUDA Core、4 个 Tensor Core；整卡共有 **6912 个 FP32 CUDA Core、432 个 Tensor Core**。
- 此外还有 5 个 HBM2e 显存堆栈，总容量 80GB，带宽约 2TB/s。
- **SM 是 GPU 执行和调度的基本单元**：Kernel 启动后，Block 被分配到 SM，SM 负责把 Block 内的 Warp 派发到 CUDA Core 或 Tensor Core 执行；Triton 等编程模型中的 Block 也对应这一层。
- 代际变化：A100 每个 SM 有 4 个第三代 Tensor Core；H100 / H200 升级为第四代 Tensor Core，支持 FP8 和 Transformer Engine；B200 使用第五代 Tensor Core，并引入 Tensor Memory（TMEM）与 TMA 异步搬运。

![GA100 核心架构（完整设计 8 GPC / 128 SM，A100 产品启用 108 SM）](images/ch3-ga100-architecture.jpg)

*图源：[DataWhale《第 3 章 GPU 入门》][ch3]*

![SM 内部结构](images/ch3-sm-architecture.jpg)

*图源：[DataWhale《第 3 章 GPU 入门》][ch3]*

### 2.3 Tensor Core 与计算精度

Tensor Core 是专为矩阵乘加（MMA）设计的硬件单元，是 AI 计算的核心。A100 使用第三代 Tensor Core，H100 / H200 为第四代，B200 为第五代。

- **TF32**：8 位指数 + 10 位尾数，具有 FP32 的数值范围和接近 FP16 的精度，输入和输出容器仍为 FP32，用于加速矩阵乘。
- **精度演进**：A100 支持 TF32 / FP16 / BF16 / INT8 / FP64；H100 / H200 新增 FP8；B200 新增 FP4（NVFP4），进一步降低推理的算力和显存开销。
- **稠密 vs 稀疏**：稠密计算对所有元素（包括 0）都做乘加；2:4 结构化稀疏要求每 4 个连续值最多保留 2 个非零值，硬件只读取非零值和索引，跳过零值计算，理论吞吐约为稠密的 2 倍。

| 精度（稠密口径） | A100 80GB | H100 SXM | H200 | B200 |
|---|---:|---:|---:|---:|
| FP16 / BF16 | 312 TFLOPS | 989 TFLOPS | 989 TFLOPS | 2,250 TFLOPS |
| TF32 | 156 TFLOPS | 495 TFLOPS | 495 TFLOPS | 1,125 TFLOPS |
| FP8 | — | 1,979 TFLOPS | 1,979 TFLOPS | 4,500 TFLOPS |
| FP4 | — | — | — | 9,000 TFLOPS |

> A100 还支持 INT8 624 TOPS（稀疏 1248 TOPS）和 FP64 19.5 TFLOPS；表中算力均为稠密 Tensor Core 口径，稀疏算力约为表中数值的 2 倍。

### 2.4 各代 GPU 规格对比

下表为常见数据中心 GPU 的规格对比（算力为稠密 Tensor Core 口径；具体板卡和封装会略有不同）：

| 型号 | 架构 | SM | 显存 | 显存带宽 | FP16 / BF16 稠密 | FP8 稠密 | NVLink | TDP | 关键变化 / 定位 |
|---|---|---:|---|---|---:|---:|---|---:|---|
| V100 | Volta | 80 | 32GB HBM2 | 900 GB/s | 125 TFLOPS | — | 300 GB/s（NVLink 2） | 300W | 首次引入 Tensor Core |
| A100 80GB | Ampere | 108 | 80GB HBM2e | 2,039 GB/s | 312 TFLOPS | — | 600 GB/s（NVLink 3） | 300W / 400W | TF32 / BF16、MIG、第三代 Tensor Core |
| H100 SXM | Hopper | 132 | 80GB HBM3 | 3,350 GB/s | 989 TFLOPS | 1,979 TFLOPS | 900 GB/s（NVLink 4） | 700W | FP8、Transformer Engine、NVLink 4.0 |
| H200 | Hopper | 132 | 141GB HBM3e | 4,800 GB/s | 989 TFLOPS | 1,979 TFLOPS | 900 GB/s（NVLink 4） | 700W | 显存容量和带宽更大，适合长序列推理 |
| B200 | Blackwell | 160（148 启用） | 180GB HBM3e | 8,000 GB/s | 2,250 TFLOPS | 4,500 TFLOPS | 1,800 GB/s（NVLink 5） | 最高 1000W | 第五代 Tensor Core、FP4、双 die 封装 |
| L40S | Ada | 142 | 48GB GDDR6 | 864 GB/s | 362 TFLOPS | 733 TFLOPS | — | 350W | 推理 / 多媒体 |

> 选型时要注意：同一架构的 SXM 与 PCIe 版本在功耗、频率和互联能力上可能差异明显；算力必须说明精度、稠密 / 稀疏口径以及执行路径。B200 为双 die 封装，160 个物理 SM 中启用 148 个（不同整机配置可能略有差异）。

## 三、GPU 执行模型

### 3.1 执行粒度与软硬件对应

- **Grid**：一次 Kernel 启动的所有线程，覆盖整个 GPU。
- **Block（线程块 / CTA，Cooperative Thread Array）**：由若干线程组成，整体调度到一个 SM；一个 Block 必须全部映射到同一个 SM，不能拆分到多个 SM；Block 独占分配给它的共享内存和寄存器资源。
- **Warp（线程束）**：32 个连续线程组成，是 SM 调度的最小单位。
- **Thread（线程）**：最细粒度的执行单元，执行同一份 Kernel 代码，但操作不同数据；每个线程有私有寄存器和 `threadIdx`。

| 软件层次 | 硬件层次 | 对应关系 |
|---|---|---|
| Grid | GPU 芯片 | 一次 Kernel 启动对应一个 Grid，覆盖整个 GPU |
| Thread Block Cluster | GPC | Hopper 及以后支持；Cluster 内 Block 保证调度在同一个 GPC，可跨 TPC 但不跨 GPC |
| Thread Block / CTA | SM | 一个 Block 整体调度到一个 SM；一个 SM 可同时驻留多个 Block |
| Warp（32 线程） | SM 子分区 / Warp Scheduler | 32 个连续线程组成 1 个 Warp，由调度器发射指令 |
| Thread | Warp 中的 lane | 逻辑执行流，由 Warp 指令驱动，不固定绑定到某个物理 CUDA Core |
| — | TPC | 硬件中间层，通常包含 2 个 SM，对编程透明 |

> 记住核心对应：**Block / CTA ↔ SM，Warp ↔ Warp Scheduler，Thread ↔ lane**。SM 对应的是 Block/CTA，不是单个 Thread；Block 不能跨 SM，但一个 SM 可以同时运行多个 Block。

![CUDA 编程模型：Grid、Block 与 Thread](images/ch3-cuda-programming-model.png)

*图源：[AI Infra Guide](https://caomaolufei.github.io/AIInfraGuide/)*

### 3.2 SM 调度与 SIMT

- SM 拥有一套控制逻辑，可以执行分支判断等指令；SP 负责把相同指令应用到不同数据片段，实现并行计算。
- SM 同时管理大量线程，线程切换几乎没有开销，不需要像 CPU 那样为每个线程保存大量状态。
- SM 内部有 4 个 Warp 调度器 / 4 条独立指令流水线，每个时钟周期可以同时向不同 Warp 发射指令。
- **SIMT（Single Instruction, Multiple Threads，单指令多线程）**：SM 以 Warp 为单位取指，把同一条指令广播给 Warp 内 32 个线程，每个线程用自己的私有寄存器处理不同数据。
- **Warp Divergence（线程束分化）**：同一 Warp 内的线程遇到 `if-else` 等不同分支时，SM 无法同时执行两条指令，只能通过掩码先执行一条路径，再执行另一条路径；分歧严重时性能接近减半，应尽量避免 Warp 内分支分化。

![SIMT 执行流程：Block 分配到 SM，Block 内划分 Warp，Warp 由 Warp Scheduler 发射](images/ch3-sm-execution.jpg)

*图源：[DataWhale《第 3 章 GPU 入门》][ch3]*

**SIMT 与 SIMD 的对比**：

| 特性 | SIMT（GPU） | SIMD（如 CPU 的 AVX） |
|---|---|---|
| 执行粒度 | 多线程，每个线程有独立的指令地址计数器和寄存器状态 | 一组向量通道共享同一指令地址 |
| 分支处理 | 支持线程级分支，通过掩码处理分化 | 所有通道统一执行，分支困难 |
| 硬件实现 | 硬件调度器动态管理线程和掩码 | 编译器把数据打包成向量指令 |
| 典型实现 | NVIDIA GPU | CPU 的 AVX / NEON 等向量指令 |

## 四、GPU 内存层次

GPU 内存采用分级结构，利用时间局部性和空间局部性：离计算核心越近，访问速度越快，但容量越小、成本越高。

| 层级 | 位置 / 作用域 | A100 参考 | 延迟参考 | 管理方式 |
|---|---|---|---|---|
| 寄存器 Register | SM 内，线程私有 | 256KB/SM，每线程最多 255 个 32 位寄存器 | 最低（随指令依赖变化） | 编译器自动分配 |
| L1 / 共享内存 Shared Memory | SM 内，Block 共享 | L1 + Shared 共 192KB/SM，Shared 最多 164KB | L1 约 33 cycles；Shared 读 / 写约 23 / 19 cycles | L1 自动；Shared 由程序显式使用（`__shared__`） |
| L2 Cache | GPU 内所有 SM 共享 | 40MB | 约 200 cycles | 硬件自动管理 |
| 全局内存 Global / HBM | 片外显存，所有线程可见 | 80GB，带宽约 2TB/s | 约 290 cycles | 手动分配（`cudaMalloc`） |

- **其他型号对比**：以上容量和延迟为 A100 参考值。H100 / H200 的每 SM 共享内存最高 228KB、L2 约 50MB，显存分别为 80GB HBM3（3.35TB/s）和 141GB HBM3e（4.8TB/s）；B200 使用 180GB HBM3e（约 8TB/s），并在 SM 内提供 256KB Register File 与 256KB TMEM（Tensor Memory），由 TMA 异步搬运数据到 Tensor Core。
- **为什么分这么多层**：电信号传播距离有限，片上通信延迟低但容量小，片外显存容量大但延迟高；通过分层缓存，把经常访问的数据放在离 SM 更近的地方。
- **局部性**：L2 缓存利用时间局部性，缓存重复访问的权重；共享内存利用空间局部性，手动加载 Tiling 分块数据供 Block 内复用；Warp 内线程访问连续数据时可实现合并访存。
- **内存墙**：片上访问约 20~33 cycles，L2 / HBM 约 200~300 cycles；如果 Kernel 频繁访问 HBM，SM 大部分时间在等数据，算力无法发挥。显存带宽增长远慢于算力增长，这就是 LLM 推理中 Decode 阶段的核心瓶颈。
- **CPU 与 GPU 内存系统的区别**：

| 特性 | GPU（A100） | CPU |
|---|---|---|
| 主存带宽 | 约 2TB/s（HBM2e） | 数百 GB/s |
| 缓存控制 | 共享内存手动管理 | 缓存全自动管理 |
| 线程寄存器 | 最多 255 个 / 线程 | x86-64 通用寄存器较少（约 16 个） |
| 延迟策略 | 通过大量 Warp 切换隐藏延迟 | 降低单线程延迟（分支预测、乱序执行） |

![GPU 的内存层次模型](images/ch3-memory-model.jpg)

*图源：[DataWhale《第 3 章 GPU 入门》][ch3]*

## 五、LLM 推理在 GPU 上的执行流程

### 5.1 为什么 LLM 推理离不开 GPU

1. **推理本质是海量矩阵运算**：Attention 的 `QKᵀ`、注意力加权求和、各层线性投影和 FFN，都是大规模矩阵乘法，适合 GPU 的 CUDA Core / Tensor Core 并行处理。
2. **大模型需要极高显存带宽**：如 70B 模型 FP16 权重约 140GB，每生成一个 Token 都要把相关权重和 KV Cache 从显存搬到计算单元，需要 HBM 的高带宽（A100 约 2TB/s，H100 约 3.35TB/s，H200 约 4.8TB/s，B200 约 8TB/s）。
3. **GPU 用吞吐量掩盖延迟**：大量 Warp 在等待访存时切换到其他就绪线程，让计算单元和显存带宽持续工作，契合推理时多请求、大批量的场景。
4. **软件生态成熟**：CUDA、PyTorch、FlashAttention、PagedAttention 等工具和算子让 GPU 成为 LLM 训练与推理的事实标准。

### 5.2 GPU 执行一次推理的过程

1. **CPU 准备**：模型加载时权重传入 GPU；请求到达后 CPU 完成分词，准备 token IDs，并通过 PCIe 将输入传入 GPU。
2. **启动 Kernel**：CPU 通过内核启动指令通知 GPU 执行，定义 Grid / Block 的规模。
3. **矩阵分块**：GPU 把矩阵乘法拆成多个 Tile，每个 Block 负责一个 Tile，Block 内再分配给 Warp 和 Thread，每个线程计算结果矩阵中的一个或几个元素。
4. **SM 内部数据流**：从全局内存（HBM）加载数据到共享内存 → 线程从共享内存读取到寄存器 → CUDA Core 或 Tensor Core 做乘加 → 结果写回全局内存。
5. **逐层计算**：完成 Embedding → QKV 投影 → Attention → FFN，最终输出 Token，并自回归进入下一轮 Decode。

### 5.3 Prefill 与 Decode 在 GPU 上的差异

| 阶段 | 核心任务 | 计算类型 | GPU 瓶颈 | 典型优化 |
|---|---|---|---|---|
| **Prefill** | 一次处理整段 Prompt | 批量矩阵乘法（GEMM），并行度高，**计算密集** | Tensor Core 算力 | 提高并行度、算子融合、批处理、利用好矩阵乘法 |
| **Decode** | 逐 Token 自回归生成 | 矩阵-向量乘法（GEMV），严格串行，**访存密集** | HBM 带宽（模型权重 + KV Cache） | KV Cache、量化、Continuous Batching |

- **Prefill**：输入的所有 Token 作为一个大矩阵并行处理，权重加载一次即可服务很多 Token，Tensor Core 容易打满。
- **Decode**：每次只处理 1 个 Token 的向量，计算量远小于 Prefill，但要从 HBM 读取全部权重和不断增长的 KV Cache；GPU 计算单元常因等待数据而空闲。

## 六、总结

- **设计哲学**：CPU 用复杂控制逻辑换低延迟，GPU 用大量简单计算单元换高吞吐，适合 LLM 的矩阵乘加。
- **硬件层次**：A100 按 GPC → TPC → SM 组织，SM 是调度执行基本单元，Tensor Core 是矩阵加速核心；不同 GPU 代次主要体现在 Tensor Core 精度、显存容量 / 带宽和互联能力。
- **执行模型**：Grid → Block → Warp → Thread；Block 映射到 SM，Warp 是 32 线程的调度单位；SIMT 通过掩码处理分支，要避免 Warp 分化。
- **内存层次**：Register → Shared / L1 → L2 → HBM，越靠近 SM 越快但容量越小；HBM 带宽和延迟构成内存墙。
- **推理流程**：Prefill 是计算密集的 GEMM，瓶颈在 Tensor Core 算力；Decode 是访存密集的 GEMV，瓶颈在 HBM 带宽。

## 七、测试题

**1. LLM 推理的几个阶段分别是什么，各自有什么特点，为什么 GPU 成为 LLM 推理的主要工具？**

- 阶段：预处理（CPU 分词、准备 token IDs）→ Prefill（一次并行处理整段 Prompt，建立 KV Cache，得到首个 Token）→ Decode（逐 Token 自回归生成，复用 KV Cache，直到 EOS或者OOM等）。
- Prefill 并行度高、计算密集，偏 Tensor Core 算力；Decode 串行、访存密集，受 HBM 带宽和 KV Cache 限制。
- GPU 适合的原因：LLM 的核心是矩阵乘加，并行度高；HBM 显存带宽远高于 CPU 内存；大量 Warp 可通过切换隐藏访存延迟；CUDA 和 PyTorch 等软件生态成熟。

**2. 请简述 CPU 与 GPU 在架构设计上的本质区别，并说明为何 GPU 适合深度学习中的矩阵运算。**

- CPU 优化**低延迟**：核心少而复杂，大量晶体管用于控制逻辑、分支预测和缓存，适合串行和分支密集的任务。
- GPU 优化**吞吐量**：大量简单的 CUDA Core，控制逻辑少，依靠大量线程 / Warp 切换隐藏延迟，适合同质并行计算。
- 深度学习的线性层、Attention 和反向传播本质都是大规模矩阵乘加，分支少、数据并行度高，正好适合 GPU 的 CUDA Core 和 Tensor Core。

**3. 描述 LLM 推理的 Prefill 和 Decode 两个阶段在计算类型、瓶颈资源以及典型优化手段上的不同。**

| 阶段 | 计算类型 | 瓶颈资源 | 典型优化 |
|---|---|---|---|
| Prefill | 批量矩阵乘法（GEMM），并行度高 | Tensor Core 算力（计算密集） | 批处理、算子融合、提高 Tensor Core 利用率 |
| Decode | 矩阵-向量乘法（GEMV），逐 Token 串行 | HBM 带宽，主要搬运权重和 KV Cache（访存密集） | KV Cache、量化、Continuous Batching |

## 配图来源

- **DataWhale《第 3 章 GPU 入门》**（[原文链接][ch3]）：`ch3-cpu-vs-gpu.png`、`ch3-a100-pcb.svg`（摄影：Stas Bekman，2022）、`ch3-ga100-architecture.jpg`、`ch3-sm-architecture.jpg`、`ch3-sm-execution.jpg`、`ch3-memory-model.jpg`。
- **AI Infra Guide**（[https://caomaolufei.github.io/AIInfraGuide/](https://caomaolufei.github.io/AIInfraGuide/)）：`ch3-cuda-programming-model.png`，以及此前 GPU 笔记中积累的其他截图配图（如 `gpu-hardware-architecture.png`）。

## 参考资料

- [NVIDIA A100 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/a100/)
- [NVIDIA H100 GPU](https://www.nvidia.com/en-us/data-center/h100/)
- [NVIDIA H200 GPU](https://www.nvidia.com/en-us/data-center/h200/)
- [NVIDIA DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/)
- [NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s/)
- [Cornell Virtual Workshop：Blackwell B200](https://cvw.cac.cornell.edu/gpu-architecture/horizon-gpus-blackwell-b200/b200_sm)
- [AIInfraGuide-GPU基础知识：从硬件架构到AI计算](https://caomaolufei.github.io/AIInfraGuide/prerequisites/%E6%A8%A1%E5%9D%97%E4%B8%80-%E5%89%8D%E7%BD%AE%E7%9F%A5%E8%AF%86/gpu/gpu-basics/)
- [DataWhale sglang-gpu入门](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC3%E7%AB%A0_GPU%E5%85%A5%E9%97%A8.md)
