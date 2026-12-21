# task4 mini-sglang：推理引擎长什么样 学习笔记

本笔记对应《第 1 章 mini-sglang：推理引擎长什么样》，结合 Part I 的推理与 GPU 笔记，以及 mini-sglang 官方仓库（参考提交 `9a91cfa`）整理。

## 一、从模型调用到推理引擎

### 1.1 最简生成循环的不足

最简单的自回归生成循环：

```python
input_ids = tokenizer.encode(prompt)

for _ in range(max_new_tokens):
    logits = model(input_ids)
    next_token = sample(logits[:, -1, :])
    input_ids = append(input_ids, next_token)

output = tokenizer.decode(input_ids)
```

这段代码可以生成文本，但作为服务还有两类问题：

- **重复计算**：每一轮都把完整 `input_ids` 重新送入模型，Decode 阶段会反复计算。
- **无法组织多请求**：多个请求到达时，需要处理排队、batch 组成、停止条件、KV Cache 的分配 / 复用 / 释放，以及 Token 的流式返回。

换句话说，上面的代码完成了模型的计算，但是缺少了推理引擎部分的分工，二者的区别在于：

- **模型**：负责前向计算、输出 logits、采样。
- **推理引擎**：负责请求生命周期、计算调度、状态与缓存管理，以及服务接口。

即：**模型负责计算，推理引擎负责组织计算**。

### 1.2 推理引擎的四项核心职责

| 职责 | 主要内容 | mini-sglang 对应模块 |
|---|---|---|
| **输入输出管理** | 接收文本、采样参数和长度限制；Tokenizer 编码输入，Detokenizer 解码输出，必要时流式返回 | `server/`、`tokenizer/`、`message/` |
| **请求编排** | 记录输入长度、已生成长度、停止条件和缓存状态；处理完成、取消、出错等清理 | `scheduler/scheduler.py`、`core.py` |
| **计算调度** | 决定每一轮哪些请求进入 batch，以及执行 Prefill 还是 Decode | `scheduler/prefill.py`、`decode.py` |
| **状态和内存管理** | 管理 KV Cache 等数据，负责空间分配、复用和释放 | `kvcache/`、`scheduler/cache.py`、`table.py` |

## 二、mini-sglang 的总体架构

### 2.1 四层逻辑视图

逻辑上分为四层：

- **接口层**：请求如何进入、结果如何返回。
- **编排层**：当前有哪些请求、这一轮执行什么。
- **执行层**：模型如何完成一次前向计算和采样。
- **状态与内存层**：请求状态、KV Cache 等数据放在哪里。

### 2.2 进程视图与通信

![mini-sglang 进程与模块分工](images/ch4-process-arch.svg)

*图：mini-sglang 主要进程与模块分工（大模型基于依据mini-sglang的 `docs/structures.md` 与 `server/launch.py`绘制）*

- **API Server**：基于 FastAPI，提供 OpenAI 兼容接口，并通过 SSE 流式返回。
- **Tokenizer Worker**：文本 → `input_ids`。
- **Detokenizer Worker**：Token ID → 增量文本。
- **Scheduler Worker**：每个 TP Rank 一个，管理请求队列、Prefill / Decode 调度和缓存；Rank 0 接收 Tokenizer 请求并向其他 Rank 同步。
- **Engine**：每个 TP Worker 一个，管理模型、Context、KV Cache、Attention 后端、Sampler 和 CUDA Graph Runner。

通信方式：

- Worker 之间的控制消息使用 **ZMQ**。
- 多卡之间的张量交换使用 **NCCL / `torch.distributed`**。
- Rank 0 Scheduler 收到 Tokenizer 的请求后广播给其他 TP Rank；计算完成后把输出 Token 交给 Detokenizer。

### 2.3 请求流转与控制路径 / 数据路径
整个请求过程，可以区分为两类路径：
- **控制路径**：传递请求状态与调度决策，决定「这一轮算谁」，主要由 Scheduler 处理。
- **数据路径**：传递 `input_ids`、位置、logits 和 KV Cache，决定「这一轮拿什么算」，主要经过 Batch、Model Runner 和 Attention 后端。

请求状态可以抽象为：

```text
WAITING → PREFILL → DECODE → FINISHED
                     ↘ ABORTED
```

| 状态 | 含义 |
|---|---|
| `WAITING` | 请求已接收，尚未进入模型计算 |
| `PREFILL` | 处理整段 Prompt，建立初始 KV Cache，得到第一个输出 Token 的 logits |
| `DECODE` | 每轮处理新 Token，并追加 KV Cache |
| `FINISHED` | 命中结束 Token 或达到最大生成长度 |
| `ABORTED` | 请求取消、超时或执行出错 |

一次请求的主要流程：

1. API Server 收到文本和生成参数；
2. Tokenizer 将文本编码为 `input_ids`；
3. 创建请求对象并加入等待队列；
4. Scheduler 选择请求，组织 Prefill batch；
5. Model Runner 完成前向计算，写入初始 KV Cache；
6. Sampler 根据 logits 选择第一个 Token；
7. 请求转入 Decode，每轮生成一个后续 Token；
8. 达到长度限制后，Detokenizer 将 Token ID 转成文本并返回。

## 三、源码结构与核心对象

### 3.1 源码目录与职责
根据mini-sglang的代码库分类
```text
python/minisgl/
├── attention/       # Attention 后端与元数据
├── benchmark/       # 基准测试
├── distributed/     # 分布式执行（TP）
├── engine/          # 单个 TP Worker 上的模型、缓存、执行与采样
├── kernel/          # 底层计算 kernel
├── kvcache/         # KV Cache 池、句柄与不同缓存实现
├── layers/          # Transformer 层
├── llm/             # 面向 Python 用户的 LLM 接口
├── message/         # Worker 之间传递的可序列化消息
├── models/          # 模型结构
├── moe/             # MoE 相关后端
├── scheduler/       # 调度器、请求队列和批次管理
├── server/          # API Server、命令行参数与启动逻辑
├── tokenizer/       # Tokenize 与 Detokenize
├── utils/           # 通用工具
├── core.py          # 跨模块共享的数据结构
└── __main__.py      # python -m minisgl 的入口
```
让大模型帮忙进一步总结了mini-sglang中，几个关键模块的详细职责：
| 文件 / 目录 | 关键类 / 函数 | 职责 |
|---|---|---|
| `server/launch.py` | `launch_server()`、`_run_scheduler()` | 启动 Scheduler、Tokenizer、Detokenizer 子进程与 API Server |
| `server/api_server.py` | `FrontendManager`、`stream_chat_completions()` | FastAPI 接口、请求状态跟踪与 SSE 流式输出 |
| `scheduler/scheduler.py` | `Scheduler._process_one_msg()`、`_schedule_next_batch()`、`_prepare_batch()`、`_forward()`、`_process_last_data()` | 调度核心：收消息、组 batch、驱动前向、处理结果 |
| `scheduler/prefill.py` | `PrefillManager`、`PrefillAdder`、`ChunkedReq` | 等待请求管理、前缀匹配后的 `cached_len` 计算、Chunked Prefill token 预算 |
| `scheduler/decode.py` | `DecodeManager` | 管理正在 Decode 的请求，过滤已完成请求 |
| `scheduler/cache.py` / `table.py` | `CacheManager`、`TableManager` | 缓存策略与请求槽位 / token pool / page table 管理 |
| `engine/engine.py` | `Engine`、`forward_batch()` | 模型、Context、KV Cache、Attention、Sampler、CUDA Graph 的统一执行入口 |
| `engine/sample.py` / `graph.py` | `Sampler`、`GraphRunner` | 批量采样参数准备与 CUDA Graph pad / replay |
| `kvcache/` | `MHAKVCache`、`NaiveCacheManager`、`RadixCacheManager` | KV Cache 池与前缀缓存策略 |
| `attention/` | FlashAttention / FlashInfer 后端 | 准备 Attention metadata 并执行注意力计算 |
| `core.py` | `SamplingParams`、`Req`、`Batch`、`Context` | 跨模块共享的数据结构 |
| `message/` | `UserMsg`、`DetokenizeMsg`、`AbortBackendMsg`、`UserReply` | Worker 间消息定义 |

### 3.2 一次请求的源码调用链

可以先只看三个阶段：**启动进程 → 请求入队 → 调度循环执行**。让大模型帮忙总结了一个调用链。

![一次请求在 mini-sglang 中的源码调用链](images/ch4-call-chain.svg)

*图：mini-sglang 一次请求的源码调用链（大模型绘制，对应 `api_server.py`、`scheduler.py`、`engine.py`）*

**阶段一：启动时初始化对象**

```text
python -m minisgl
  → __main__.py
  → server/launch.py: launch_server()
      ├─ _run_scheduler() × TP 数：Scheduler(args) → Engine(config)
      ├─ tokenize_worker()：Tokenizer + Detokenizer
      └─ run_api_server()：FastAPI / FrontendManager
```

- `Scheduler` 创建时初始化 `PrefillManager`、`DecodeManager`、`CacheManager`、`TableManager`。
- `Engine` 创建时初始化模型、`Context`、KV Cache Pool、page table、Attention 后端、`Sampler` 和 `GraphRunner`。

**阶段二：请求从 API 进入等待队列**

```text
api_server.py: FrontendManager
  → ZMQ → tokenizer/tokenize.py
  → UserMsg(uid, input_ids, SamplingParams)
  → Scheduler._process_one_msg()
  → PrefillManager.add_one_req()
```

- 如果是 `AbortBackendMsg`，则走取消分支，释放对应请求的资源。
- 请求“等待被调度”。

**阶段三：调度循环与结果处理**

```text
Scheduler.run_forever()
  → overlap_loop() / normal_loop()
      → receive_msg()
      → _schedule_next_batch()
          ├─ PrefillManager.schedule_next_batch()
          └─ DecodeManager.schedule_next_batch()
      → _prepare_batch()
      → _forward() → Engine.forward_batch()
      → _process_last_data()
```

- `_prepare_batch()`：pad batch、`CacheManager.allocate_paged()`、生成 positions / input mapping / write mapping，并准备 Attention metadata 与采样参数。
- `_forward()`：设置 `batch.input_ids` 后调用 `Engine.forward_batch()`；后者在 `ctx.forward_batch(batch)` 中执行 `model.forward()` 或 CUDA Graph replay，然后 `Req.complete_one()`，由 `Sampler.sample()` 产出下一个 Token。
- `_process_last_data()`：把新 Token 追加到 `Req`，发送 `DetokenizeMsg`；请求完成时释放 table 与缓存，Prefill 完成的请求把前缀写入前缀缓存。
- Detokenizer 把 Token 解码成增量文本，经 `UserReply` 回传 API Server，最终以 SSE 流式返回客户端。

> **Scheduler 决定“这一轮算谁”，`_prepare_batch()` 基于调度结果，准备 `Batch`，`Engine.forward_batch()` 负责把这个 `Batch` 算出来。**

### 3.3 核心对象


| 对象 | 含义 | 关键内容 |
|---|---|---|
| `SamplingParams` | 采样配置 | `temperature`、`top_k`、`top_p`、`ignore_eos`、`max_tokens` |
| `Req` | 单个请求状态 | `input_ids`、`cached_len`、`device_len`、`extend_len`、`uid`、`table_idx`、`sampling_params`、`cache_handle` |
| `Batch` | 一次模型执行所需的请求集合 | `reqs`、`phase`（prefill / decode）、`input_ids`、`positions`、`out_loc`、`padded_reqs`、`attn_metadata` |
| `Context` | 一次前向共享的运行时环境 | KV Cache Pool、Attention 后端、当前 Batch、`page_table` 等 |

`Req` 中需要区分两个长度：

- `device_len`：请求当前已经拥有的 Token 数；
- `cached_len`：其中 KV 已经可以复用的长度；
- `extend_len = device_len - cached_len`：本轮还需要新计算的 Token 数。

```text
Context
  ├── KV Cache Pool
  ├── Attention Backend
  └── 当前 Batch
          └── 多个 Req
                  └── SamplingParams + Cache Handle
```

## 四、Part II 的实现路线

实现过程的顺序：

```text
先读懂请求如何流转
        ↓
保证生成正确
        ↓
发现历史计算重复 → KV Cache
        ↓
发现程序无法服务用户 → HTTP / Streaming
        ↓
发现多个请求互相等待 → Continuous Batching / Scheduler
        ↓
发现缓存占用和碎片化 → Paged KV Cache
        ↓
发现请求之间存在共享前缀 → Prefix Caching
        ↓
发现单卡容量和算力不足 → Tensor Parallelism
        ↓
发现 Decode 仍然逐 token 受限 → Speculative Decoding
```

## 五、实验：观察一次请求的完整流程

用大模型进行了一个实验设计，期望用一个实际请求把“API Server → Tokenizer → Scheduler → Engine → Sampler → Detokenizer → 流式返回”串起来，确认架构图和源码调用链对应真实运行过程。

**环境**：沿用 task1 的环境，模型为 Qwen3-0.6B。

### 5.1 启动服务

```bash
conda activate minisgl
git clone https://github.com/sgl-project/mini-sglang.git ~/mini-sglang
cd ~/mini-sglang
uv pip install -e .

python -m minisgl \
  --model "Qwen/Qwen3-0.6B" \
  --model-source modelscope \
  --host 0.0.0.0 --port 1919 \
  2>&1 | tee /tmp/minisgl.log
```

### 5.2 确认进程与启动日志

```bash
ps -ef | grep -E 'minisgl|python' | grep -v grep
grep -E 'Tokenize server|Scheduler is ready|API server is ready|Uvicorn running' /tmp/minisgl.log
```

API Server 运行在主进程中；`ps` 里子进程显示为 `spawn_main ... --multiprocessing-fork` 属正常现象（默认 1 个 Scheduler + 1 个 Tokenizer/Detokenizer 合并 Worker）。

![服务启动日志](images/ch4-service-ready.png)

*图：日志确认 Tokenizer / Scheduler / API Server 就绪*

### 5.3 发送一个流式请求

```bash
curl -N -s -w "\nTTFB=%{time_starttransfer}s Total=%{time_total}s\n" \
  http://127.0.0.1:1919/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用三句话解释什么是 KV Cache。/no_think"}],
    "max_tokens": 128,
    "temperature": 0,
    "stream": true
  }' | tee /tmp/minisgl_stream.txt
```

![流式请求返回](images/ch4-streaming-request.png)

*图：流式请求返回 SSE chunk 与 TTFB / Total*

此外，另开一个终端观察服务日志：

```bash
tail -f /tmp/minisgl.log
```

### 5.4 对照源码链路

- API Server 接收请求 → Tokenizer 编码成 `input_ids`，发送 `UserMsg`；
- `Scheduler._process_one_msg()` 入队 → `_schedule_next_batch()` 组 batch → `_prepare_batch()` 准备输入；
- `Engine.forward_batch()` 执行前向并采样；
- `_process_last_data()` 发送 `DetokenizeMsg` → Detokenizer 解码 → API Server 通过 SSE 流式返回。

### 5.5 结果记录

| 观察项 | 结果 |
|---|---|
| 启动后的 Worker 进程 | 主进程 API Server + 2 个子进程（Scheduler、Tokenizer/Detokenizer 合并） |
| 1919 端口监听 | 正常，curl 返回 200 OK |
| 是否逐 chunk 流式返回 | 是 |
| chunk 数量 / 输出文本 | 逐段返回，正常输出 KV Cache 解释 |
| TTFB / Total（curl 输出） | 热请求约 5.7ms / 199ms；首次冷启动约 20.3s |
| 服务日志中的请求记录 | 有 POST 200 OK，之后 Scheduler idle；首次有 prefill JIT 编译 |
| 结论 | 单请求流程跑通，首次有 JIT 预热，热请求正常 |

## 六、总结

- 模型负责前向计算与采样，推理引擎负责请求管理、调度、缓存、采样和服务化。
- 推理引擎的四项职责：输入输出管理、请求编排、计算调度、状态与内存管理。
- 请求生命周期：`WAITING → PREFILL → DECODE → FINISHED`，异常进入 `ABORTED`。
- 控制路径决定「算谁」，数据路径决定「拿什么数据算」。
- `Req`、`Batch`、`Context` 将请求状态、一次模型执行和运行时环境连接起来。
- Part II 按「正确性 → 效率 → 服务化 → 调度 → 内存管理 → 扩展」的顺序增量实现。

## 七、测试题

**1. 为什么一个能够运行 `model(input_ids)` 的程序还不能称为完整的推理引擎？**

- 它只完成了单次前向和采样，在真实场景中，请求往往不止一个，想要高效率计算，就要面临batch 调度、停止条件、KV Cache 存储与释放、流式返回和服务接口等工程问题。

**2. 推理引擎和模型本身分别负责哪些工作？**

- 模型：前向计算、输出 logits、采样。
- 推理引擎：输入输出管理、请求编排、计算调度、状态与内存管理、服务接口与流式返回。

**3. `Req`、`Batch` 和 `Context` 分别表示什么？它们之间有什么关系？**

- `Req` 表示单个请求的状态与缓存句柄；`Batch` 表示一次模型执行的一组请求及其输入组织；`Context` 保存一次前向共享的运行时依赖（KV Cache Pool、Attention 后端、当前 Batch）。关系为 `Context → Batch → 多个 Req`。

**4. 一个请求从进入系统到返回结果，可能经历哪些状态？何时进入 `FINISHED` 或 `ABORTED`？**

- `WAITING → PREFILL → DECODE → FINISHED`；遇到 EOS 或达到最大长度会进入到 `FINISHED`状态，而取消、超时或出错会进入 `ABORTED`状态。

**5. 为什么要把控制路径和数据路径区分开？**

- 控制路径决定「算谁」，传递请求状态、调度决策和完成 / 取消事件；数据路径决定「拿什么数据算」，传递 `input_ids`、位置、logits 和 KV Cache。两者对应的功能不同，所以分开更合适。

**6. Part II 为什么先实现单请求生成，再实现 KV Cache、HTTP 服务和 Continuous Batching？**

- 先保证单请求输出正确，这样才有意义，如果牺牲的正确性过大，即使其他都有优势，还是不可用的；在可以输出，且输出正确的前提下，再逐步解决重复计算、服务化、多请求调度、内存管理和扩展性。就有点像如果不满足SLO，即使tps很高，可能意义也不大。

**7. 官方 mini-sglang 的 `engine`、`scheduler`、`kvcache`、`server` 和 `tokenizer` 目录分别承担什么职责？**

- `engine`：单 TP Worker 的模型、Context、KV Cache、Attention 后端、执行与采样；`scheduler`：请求队列、batch 组织和调度决策；`kvcache`：KV Cache 池的缓存管理；`server`：CLI 参数、API Server 与启动逻辑；`tokenizer`：Tokenize 与 Detokenize。



## 配图说明

- 自绘 SVG：`ch4-process-arch.svg`、`ch4-call-chain.svg`。
- 实验截图：`ch4-service-ready.png`、`ch4-streaming-request.png`。

## 参考资料

- [DataWhale zero-to-sglang：第 1 章 mini-sglang](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part2/%E7%AC%AC1%E7%AB%A0_mini-sglang%EF%BC%9A%E6%8E%A8%E7%90%86%E5%BC%95%E6%93%8E%E9%95%BF%E4%BB%80%E4%B9%88%E6%A0%B7.md)
- [mini-sglang 官方仓库（参考提交 9a91cfa）](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2)
- [mini-sglang：Structure of Mini-SGLang](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/docs/structures.md)
- [mini-sglang：core.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/core.py)
- [mini-sglang：scheduler.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py)
- [mini-sglang：engine.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py)
- [SGLang 官方仓库](https://github.com/sgl-project/sglang)
