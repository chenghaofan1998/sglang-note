# 第 2 章 推理入门 学习笔记

本笔记对应《第 2 章 推理入门》，结合此前的推理优化笔记整理。
学习材料：https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.md

## 一、推理是什么

大语言模型生成 Token 是一个自回归过程：根据前面的 Token 预测下一个 Token；生成第 S+1 个 Token 时，需要使用前面所有 Token 对应的 K、V。

推理链路可粗略分为两层：

- **服务层**：请求调度 → Tokenizer → 批处理 → 模型执行 → Detokenize / 流式返回。
- **模型层**：Embedding → Transformer Block → 输出 Head 得到 logits → 采样下一个 Token。

模型执行分为 Prefill 与 Decode 两个阶段，两者在并行度与算术强度上的差异，是后续优化的起点。

## 二、推理与训练

### 2.1 主要差异

| 维度 | 推理 | 训练 |
|---|---|---|
| **目标** | 使用固定参数生成输出 | 优化模型参数 |
| **计算模式** | 只做前向；步间串行、步内并行；每 Token 约 2N FLOPs | 前向 + 反向；causal mask 下序列级并行；每 Token 约 6N FLOPs |
| **显存构成** | 权重、临时激活、KV Cache 等 | 参数、梯度、优化器状态、激活 |
| **激活处理** | 当前计算临时存在，更关注峰值 | 需保存供反向传播使用 |

规模参考：32B 模型 FP16 权重约需 64GB；70B 全参微调 + AdamW 粗略按 12N 估算约需 840GB，尚未计入激活等开销。

### 2.2 协作关系

- **推理是训练的组成部分**：验证集评估、RL 中策略模型采样后由奖励模型打分，都依赖推理。
- **训练决定推理效率上限**：层数、隐藏维度等架构直接决定推理显存与计算量；GQA / MQA 等结构需在训练时确定；量化推理可配合 QAT。
- 概括：**设计时绑定，运行时协作**。

### 2.3 成本量级

以 8B 模型为例：训练一次约 6ND ≈ 7.7×10²¹ FLOPs（D≈160B tokens）；单次推理（输入 512、输出 128）约 2N×640 ≈ 1×10¹³ FLOPs。单次推理计算量远小于训练，但请求量大且持续发生，长期总成本可能超过训练，因此需要优化时延、显存占用和吞吐。

## 三、Prefill 与 Decode

### 3.1 生命周期与时延

1. **请求调度**：Prompt 经调度进入执行。
2. **Prefill**：整段 Prompt 一次前向，建立 KV Cache，并得到第一个输出 Token 的 logits。
3. **Decode**：每次输入上一个 Token，结合 KV Cache 生成下一个 Token，并把新 KV 追加到 Cache，直到 EOS 或达到最大长度。
4. **输出返回**：解码为文本，流式返回。

<img width="1440" height="575" alt="ch2-request-lifecycle" src="https://github.com/user-attachments/assets/a16ba042-49d9-44f3-86a9-29bf53d533b1" />


**时延指标**：

- **TTFT**：首 Token 延迟，受 Prefill 计算和排队调度影响。
- **TPOT / ITL**：后续每个 Token 的时间间隔，反映 Decode 访存速度和循环效率。
- **端到端延迟**；时延存在长尾，需关注 P95 / P99，不能只看平均值。

### 3.2 Prefill 阶段

- 并行处理整段 Prompt；模型权重加载一次，可服务大量 Token。
- 算术强度较高，典型高并行配置下偏 compute-bound。
- 计算量：一次线性变换 `X(N×d) × W(d×d)` 的 FLOPs 约为 `2Nd²`（乘法、加法各算 1 次），单层可拆为：
  - QKV 投影：Q、K、V 三个 `d×d` 矩阵，每个 `2Nd²`，合计 `6Nd²`；输出投影再 `2Nd²`，合计 `8Nd²`。
  - FFN：3 个线性层，中间维度约 `8/3 d`，每层 `2 × N × d × (8/3 d) = (16/3)Nd²`，合计 `16Nd²`。
  - Attention 核心：`Q(N×d) × Kᵀ(d×N)` 得到 `N×N` 分数，约 `2N²d`；再用分数乘 `V(N×d)`，再约 `2N²d`，合计 `4N²d`。
  - 单层合计 `24Nd² + 4N²d`，L 层为 `L × (24Nd² + 4N²d)`：中等长度线性项主导，很长时 Attention 二次项明显。
- Attention Score 存储随 S² 增长；优化方向包括批处理、算子融合、Tensor Core 计算优化、W8A8 联合量化。

### 3.3 Decode 阶段与 KV Cache

- Decode 每步只输入 1 个 Token，历史 K、V 固定，KV Cache 用空间换时间，避免重复计算。
- 计算量：每生成 1 个 Token（相当于 N=1），权重不变，单层可拆为：
  - 线性投影：QKV 三个 `d×d` 投影，每个 `2 × 1 × d × d = 2d²`，合计 `6d²`；输出投影再 `2d²`，合计 `8d²`。
  - FFN：3 个线性层，每个约 `2 × 1 × d × (8/3 d) = (16/3)d²`，合计 `16d²`。
  - Attention：当前 Token 的 Q（`1×d`）与历史 S 个 K（`d×S`）计算权重，约 `2Sd`；权重再乘 `V(S×d)`，再约 `2Sd`，合计 `4Sd`。
  - 单层合计 `24d² + 4Sd`，L 层为每 Token `L × (24d² + 4Sd)`：权重相关的 `24d²` 占主导，Attention 项随 S 增长。

<img width="1440" height="610" alt="ch2-kv-reuse" src="https://github.com/user-attachments/assets/8d730d8e-99ed-42d9-b1a9-58b9081e147e" />


- 复用 KV Cache 后，单步注意力随上下文长度线性增长，累计约 O(N²)；每步重算历史则可达 O(N³)。
- KV Cache 显存：M_KV = 2 × L × H_kv × d_h × T × B × s。示例：32 层、32 KV 头、head dim=128、FP16、T=4096、B=1 约 2GiB；T=131072、B=8 时约 512GiB（未计权重和激活）。
- Decode 每 Token 计算量小，但每次需读取全部权重和不断增长的 KV，算术强度极低，主要瓶颈是 HBM 带宽和 KV 容量。
- GQA / MQA 通过共享 KV 头降低 KV 占用和读取带宽，例如 32 Query 头、8 KV 头约为 MHA 的 1/4。
- 优化方向：W4A16 等权重量化、KV 量化 / 复用（Prefix Cache / RadixAttention）、减少中间矩阵 HBM 往返；小 Batch 还需关注 Kernel Launch 开销。

## 四、Roofline 模型

### 4.1 判据

P = min(P_peak, I × B_mem)

- **I（算术强度）** = FLOPs / Bytes，按实际 DRAM 搬运量计，不包含 Cache 命中。
- **拐点** = P_peak / B_mem。
- **AI < 拐点**：memory-bound，性能 ≈ AI × 内存带宽，计算单元等数据。
- **AI ≥ 拐点**：compute-bound，性能 ≈ 峰值算力，计算单元满负荷。

注意区分「显存容量不足」和「带宽受限」：Roofline 只描述带宽上限，容量问题需单独按显存预算判断。
<img width="1440" height="650" alt="ch2-roofline" src="https://github.com/user-attachments/assets/0b3c8b1b-4481-4bdf-b9e0-27ff8b330d87" />



### 4.2 两阶段判断

GEMM（A 为 M×K，B 为 K×N，BF16）：FLOPs = 2MKN，Bytes = (MK + KN + MN) × 2，AI = MKN / (MK + KN + MN)。矩阵越大，数据复用率越高，AI 越大。

- **Prefill**：AI_prefill 近似随输入长度 N 增长，长 Prompt 可进入 compute-bound，短 Prompt 仍可能 memory-bound。
- **Decode**：AI_decode 在 S 增大后趋近于 1，几乎与序列长度无关，始终偏 memory-bound。
- **LLaMA-7B / A100 参考**：拐点约 195 FLOPs/Byte；N=100 时 AI≈100，N=3000 时 AI≈2800；Decode 的 AI≈1。
- **量级对比**：Prefill 3000 tokens 约 43.4 TFLOPs，按 312 TFLOPS 理论计算约 0.14s；Decode 单 Token 约 14.4 GFLOPs，计算仅约 0.05ms，但权重 + KV 搬运约 15.5GB，按 1.6TB/s 理论约 9.7ms，明显 memory-bound。

**优化方向**：Prefill 侧做批处理、算子融合、Tensor Core、W8A8；Decode 侧做权重量化、KV Cache 复用 / 量化、减少中间矩阵 HBM 往返。

## 五、实际场景

### 5.1 Agent 协作

- 工作流为「模型生成 → 工具执行 → 结果返回 → 模型再次推理」，每轮都需处理累积的 System Prompt、工具定义和历史上下文。
- **重复 Prefill 与上下文膨胀**：大部分历史上下文已经算过；若请求结束即释放 KV Cache，下一轮就要重算，且工具结果会让输入持续变长。
- **前缀复用**：保留 KV Cache，后续相同前缀直接复用，只计算未命中部分。Causal Attention 下只能复用前缀；中间文本相同但前文不同时，K、V 也可能不同。
- 算例：10000 Token 的 Prompt 若前 9000 可复用，约省去 81% 的有效注意力位置对计算，实际加速还需结合访存和 Kernel 执行效率评估。
- 串行多 Agent 间的消息传递、状态同步还会带来网络延迟和序列化开销，并放大排队时间。

### 5.2 多轮对话

- 历史随轮次不断追加，相同前缀可复用；TTFT 随轮次增长，例如每轮增加 200 tokens、Prefill 速度为 1000 tokens/s 时，第 1 轮约 200ms，第 10 轮约 2000ms。
- KV Cache 随 T、B 线性增长；长上下文下占用大量显存，限制并发、降低吞吐，甚至 OOM。

## 六、实验结果

在大模型的帮助下，在实际环境下规划了一个实验。
实测环境：RTX 4090 24GB、Qwen3-0.6B、SGLang，`temperature=0`、`ignore_eos`、流式统计；以下为小样本验证结果。
<img width="1477" height="702" alt="image" src="https://github.com/user-attachments/assets/9ac6c26d-b427-419e-a672-c7be9269b633" />


### 6.1 Prefill / Decode 与并发

- 输入 1024、输出 64 时，单请求 TTFT 在几十到百毫秒量级；TPOT 稳定在约 2 ms/Token，明显高于按峰值算力估算的时间，Decode 阶段受显存带宽限制。
- 并发从 1 提高到 8 时，输出吞吐提升到约 1376 tok/s，但 TTFT 中位数升到约 128 ms，并发提升总吞吐的同时会抬高单请求延迟。

### 6.2 Radix Cache 开关的 TTFT 对比

场景：共享前缀约 2048 tokens + 独立短后缀 32 tokens，输出 64 tokens，顺序发送 4 个请求（第 1 个为冷请求）：

| 配置 | 冷请求 TTFT | 后续请求 TTFT | 命中 Token |
|---|---:|---:|---:|
| Radix Cache 开启 | 77.8 ms | 36.9 ~ 39.3 ms | 约 2139 / 2173（约 98%） |
| Radix Cache 关闭 | 111.9 ms（首次含冷启动） | 48.8 ~ 49.5 ms（无下降） | 0 |

结论：前缀缓存开启时，重复前缀的请求命中率接近前缀占比，TTFT 相比冷请求约下降一半；关闭缓存后缓存命中为 0，重复请求的 TTFT 不再下降，说明收益来自前缀复用而非预热效应。

### 6.3 前缀匹配边界与多轮对话

- **负例**：每个请求的前 2048 tokens 前缀不同，但中间 512 tokens 和后缀相同；命中 Token 全为 0，TTFT 为 67 ~ 98 ms（与冷请求同量级），验证 Causal Attention 下只能复用前缀。
- **多轮追加**：共享 2048 tokens 前缀、每轮追加约 200 tokens，共 5 轮；命中 Token 逐轮增长并接近上一轮完整长度（0 → 2154 → 2367 → 2575 → 2792），TTFT 保持在约 80 ms 量级，不随历史变长线性增长。

## 七、总结

- 训练并行优化参数，推理串行生成；训练决定能力上限，也决定推理效率上限。
- Prefill 并行处理 Prompt、偏 compute-bound；Decode 逐 Token 生成、偏 memory-bound。
- KV Cache 用空间换时间，但容量和带宽是长上下文、高并发的关键约束。
- 用 Roofline 的 AI 与拐点定位瓶颈，再选择量化、缓存复用、批处理等优化方向。

## 八、问题
1.训练和推理的区别与联系是什么？
 - 训练：更新参数，前向+反向，约 6N FLOPs/Token，需要存梯度、优化器状态和激活，成本高。
 - 推理：参数冻结，仅前向，逐 Token 自回归，约 2N FLOPs/Token，需要load权重+KV Cache，单次计算少但请求量大，长期成本高。
 - 联系：训练决定推理架构与上限，推理是训练评估/RL 过程中的重要组成部分，二者相互协同。
   
2.对比推理阶段的 Prefill 与 Decode 两个阶段的区别与联系，并分析各自的性能瓶颈是什么？
 - Prefill：计算是并行化的，可以通过 prefix来优化缓存命中，算术强度随上下文长度增长，对于长上下文，如果缓存命中没做好，就偏 compute-bound，瓶颈是算力。
 - Decode：每次 1 Token 串行生成，可以复用 KV，算术强度≈1，memory-bound，瓶颈是显存带宽与 KV 容量。
 - 联系：Prefill 产出首 Token 和 KV，Decode 在其基础上逐 Token 继续生成。
 - 
3.Roofline model 的意义是什么？
 - 公式 P = min(P_peak, I × B_mem)；横轴越高，表示算术强度越高，纵轴表示性能。随着算术强度，性能不断提升，直到拐点。
 - 拐点 I*=P_peak/B_mem：I<I* 带宽受限，I≥I* 算力受限。达到拐点后，性能不再提升，受到带宽限制。
 - 用一步判断瓶颈方向，指导优化选型。

4.如何使用 Roofline model 判断推理过程的性能瓶颈？请选择一个具体场景进行分析。
 以 Qwen3-0.6B + RTX 4090 为例：
 1. 硬件拐点：4090 BF16 峰值 165 TFLOPS、带宽 1 TB/s，拐点 165/1 ≈ 165 FLOPs/Byte。AI = FLOPs/搬运字节数，低于 165 是memory-bound，高于 165 是compute-bound。
 2. 模型参数：Qwen3-0.6B 共 28 层、d=1024、FFN 维度 3d，BF16 权重约 1.19GB。
 3. Prefill：线性层每 Token 30d²、Attention 8N²d，总 FLOPs 大约是 28×(30Nd² + 8N²d)。
     - N=128：0.116 TFLOPs，AI≈98 < 165。
     - N=1024：1.14 TFLOPs，AI≈960 > 165。
 4. Decode：单 Token 计算约 1.43 GFLOPs，搬运约 1.31GB，AI ≈ 1.1 ≪ 165 ，理论耗时约 1.3ms/Token，实测 TPOT 约 2ms。
因此长上下文 Prefill 优化算力利用率，Decode 优化减少显存搬运。


5.在 RAG+LLM 的应用场景中，假设需要基于多个金融领域文档作为知识库来分析经济问题，并在同一个对话窗口中进行长时间多轮交互。这种场景的主要性能瓶颈是什么？
 检索文档不断积累，上下文会逐渐变长。此时，KV Cache 随长度、并发线性膨胀，如果显存不够就容易OOM。 同时，如果prefix没做好，就容易产生大量的额外计算，而如果显存prefix做好了，计算量相对小。因此，需要综合平衡一下计算的复用和显存增长，在适当情况下总结上下文并且轮换窗口。
