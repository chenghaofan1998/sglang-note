# 第 2 章 一个请求的旅程 学习笔记

本笔记对应《第 2 章 一个请求的旅程》概念文档与代码走读文档，结合 mini-sglang 源码和 task4 已跑通的部署环境整理，基于个人笔记由AI统一整理。

## 一、核心链路：一条请求经过哪些环节

一条流式请求可以概括为五个环节：

```text
接收请求 → 分词 → 调度与计算 → 反分词 → 返回结果
```


| 环节 | 模块 | 输入 | 输出 / 动作 |
|---|---|---|---|
| **接收请求** | API Server（FastAPI） | HTTP messages / prompt、采样参数 | 分配 `uid`，发出 `TokenizeMsg`，返回 `StreamingResponse` |
| **分词** | Tokenizer Worker | 文本 | `input_ids`，发出 `UserMsg` |
| **调度与计算** | Scheduler + Engine（同进程） | `UserMsg` | 选请求、组 Batch、前向、采样，发出 `DetokenizeMsg` |
| **反分词** | Detokenizer Worker | Token ID + 每条请求的解码状态 | 增量文本，发出 `UserReply` |
| **返回结果** | API Server | `UserReply` | 通过 SSE 分块返回，结束后发送 `data: [DONE]` |

三次主要的表示转换：**文本 → token ids → logits / 下一个 token → 增量文本**。

`uid` 贯穿整条链路：各站都靠它把消息关联回同一个请求和对应的 HTTP 连接。

![一条流式请求的旅程](images/ch5-request-journey.svg)

*图：一条流式请求的旅程（AI基于笔记绘制）*

## 二、源码走读：请求在代码里怎么走

### 2.1 启动与进程分工

入口在 `server/launch.py`：

- **主进程**：解析参数，创建各子进程，然后运行 `run_api_server()` 启动 FastAPI / Uvicorn（即 API Server）。
- **Scheduler Worker**：按 TP Rank 数量创建；单卡时 1 个，多卡时每卡一个。每个 Scheduler 内部创建并持有自己的 `Engine`。
- **Detokenizer Worker**：始终 1 个；增量解码强依赖每个请求的解码状态，没必要拆多个。
- **Tokenizer Worker**：数量由 `--num-tokenizer` 决定；默认 `0` 表示与 Detokenizer 共用同一个 Worker，配置 `>0` 时会额外启动对应数量的独立 Tokenizer 进程。

启动时，每个 Scheduler 先执行 `scheduler.sync_all_ranks()` 做多卡同步；只有 `primary` rank 会向 `ack_queue` 发送 `"Scheduler is ready"`。主进程等所有 Worker 就绪后才对外提供服务。

> 因此 task4 里默认启动时 `ps` 只看到 2 个子进程：1 个 Scheduler + 1 个 Tokenizer/Detokenizer 合并 Worker；若加 `--num-tokenizer 1`，则会多出一个独立 Tokenizer 子进程。多卡时每卡还会多一个 Scheduler 子进程。

![进程分工与通信](images/ch5-multiprocess.svg)

*图：mini-sglang 的进程分工与 ZMQ 消息（AI基于笔记绘制）*

### 2.2 API Server 接收请求与流式返回

- `/v1/chat/completions` 处理函数调用 `state.new_user()` 分配 `uid`，把输入和采样参数打包成 `TokenizeMsg(uid, text, sampling_params)`，经 ZMQ 发给 Tokenizer。
- 流式请求返回 `StreamingResponse`，HTTP 连接保持打开；后续收到多少增量文字就继续吐多少。
- `send_one()` 首次发送时懒启动后台 `listen()` 协程：它从 `recv_tokenizer` 收 `UserReply`，按 `uid` 追加到 `ack_map[uid]` 并调用 `event_map[uid].set()`，唤醒等待该请求结果的协程。
- 客户端断开连接时，前台发送 `AbortMsg` → Tokenizer 转成 `AbortBackendMsg` → Scheduler 取消请求并释放资源。

### Tokenizer Worker

`tokenizer/server.py` 的大致流程：

1. 从队列收消息，累积到 `local_bs` 后形成一批；
2. 按消息类型拆成 `TokenizeMsg`、`DetokenizeMsg`、`AbortMsg` 三组；
3. `TokenizeMsg` 交给 `tokenize_manager` 完成分词；多轮对话会匹配 chat template；
4. 结果组装成 `UserMsg(uid, input_ids, sampling_params)` 发给后端 Scheduler；
5. `AbortMsg` 直接转发后端，用于取消任务。

读源码时候看到的几个实现细节和我遇到的的困惑：

- 专门用`_unwrap_msg()` 用于展开单条消息，避免在单条消息时候再套一层 `Batch*Msg`。
- 单条消息输出时会把 `batch_output` 展平为 `batch_output.data[0]`，保持消息格式统一。
- 外层只捕获 `KeyboardInterrupt` 做优雅退出，其他异常会抛出，便于暴露 Worker 崩溃。
- **三条 ZMQ 队列与编解码**：Tokenizer Worker 内有三条队列：`recv_listener`（Pull，用 `BatchTokenizerMsg.decoder` 收 `TokenizeMsg` / `AbortMsg` / `DetokenizeMsg`）、`send_backend`（Push，用 `BaseBackendMsg.encoder` 发 `UserMsg` / `AbortBackendMsg`）和 `send_frontend`（Push，用 `BaseFrontendMsg.encoder` 发 `UserReply`）。
- **编码器 / 解码器**：`message/` 中的消息类通过 `encoder / decoder`（基于 `serialize_type / deserialize_type`）把对象转成带 `__type__` 字段的 dict 再传输，接收端按类型还原对象；Tensor 单独序列化成字节。

### 2.4 Scheduler 

Scheduler 收到 `UserMsg` 后：

- 先检查输入长度是否超过模型上限；
- 通过检查后进入等待队列（`PrefillManager`）；
- 真正计算前还要检查 KV Cache 容量、能否命中前缀缓存、本轮 token 预算等条件。

主循环有两种：

| 循环方式 | 执行顺序 | 特点 |
|---|---|---|
| `normal_loop` | 收消息 → 调度 → `_forward(当前)` → `_process_last_data(当前)` | 串行，逻辑直观；空闲时 `receive_msg` 阻塞等待消息 |
| `overlap_loop` | 收消息 → 调度 → `engine.stream` 跑 `_forward(当前)` 的同时处理上一轮 `_process_last_data(上一轮)` | 用另一 CUDA stream 把 CPU 后处理和 GPU 计算重叠，吞吐更高；需要缓存上一轮 `ForwardData` 并注意去重释放 |

`_schedule_next_batch()` 先尝试 `PrefillManager.schedule_next_batch()`（处理等待中的输入），没有可执行的 Prefill batch 时才尝试 `DecodeManager.schedule_next_batch()`（让正在生成的请求继续算下一个 Token）。

`_process_last_data()` 等 GPU→CPU 拷贝完成后：

- 把新 Token 追加到请求的 host 序列；
- 判断是否达到 `max_tokens` 或生成 EOS（`ignore_eos=True` 时不因 EOS 停止）；
- 未结束请求继续；结束请求释放 table / KV Cache 资源；
- 把新 Token 和结束状态装进 `DetokenizeMsg(uid, next_token, finished)` 发回下游。

### Engine 与 Sampling

Scheduler 组好 batch 后，`_forward()` 直接调用同进程内的 `Engine.forward_batch()`：

```text
batch → 模型 forward → logits → Sampler → next token → 拷回 CPU
```

- `logits` 是词表中每个候选 Token 的分数，还不是概率。
- **greedy**：直接取 `argmax(logits)`；不需要真的做 softmax，因为 softmax 不改变大小顺序。
- **随机采样**：logits 先按温度缩放，再经 softmax 转成概率，最后按概率抽取 Token（top-k / top-p 等分支在后续章节细看）。
- Engine 还包含 CUDA Graph replay 等优化，这里先只关注前向与采样。

![logits 与采样](images/ch5-sampling.svg)

*图：greedy 与温度采样路径（AI绘制）*

### 2.6 Detokenizer 

`Detokenizer` 收到 `DetokenizeMsg` 后不能“每个 Token 单独 decode 再拼接”是因为：

- 一个 Token 可能只包含某个字符的部分字节，单独解码会出现 `�` 或截断；
- 多条请求交错返回，必须按 `uid` 保存各自的解码状态。

`DetokenizeManager` 用 `DecodeStatus` 保存每条请求的 `decoded_ids`、已解码文本以及 `read / surr / sent` 三个偏移量：

- 每轮对“累计 Token”和“上次已确认 Token”分别 batch decode，二者作差得到新增文本；
- 如果新增文本以 `�` 结尾或还不完整，就用 `find_printable_text()` 只放出安全部分；
- 确认完整后更新偏移量，只把新增部分通过 `UserReply(uid, incremental_output, finished)` 发给前台；
- `finished=True` 后删除该请求的解码状态，避免内存泄漏。

### 2.7 回到前台：终点

`listen()` 按 `uid` 收到 `UserReply` 后唤醒等待协程，把 `incremental_output` 包装成 SSE 数据块发回客户端；`finished=True` 时发送 `data: [DONE]` 并结束响应。

至此，一次请求的完整调用链为：

```text
API Server → TokenizeMsg → Tokenizer → UserMsg → Scheduler
  → _schedule_next_batch() → _prepare_batch()
  → Engine.forward_batch() → Sampler → next token
  → _process_last_data() → DetokenizeMsg → Detokenizer
  → UserReply → API Server SSE → Client
```

### 2.8 我在阅读过程中的困惑

** `token_pool`、`input_mapping`、`output_mapping` 是什么？**

- `table_idx`：请求槽位（行号）。每个运行中的请求占用一行。
- `token_pool`：与 `page_table` 形状相同的二维池（每行对应一个请求槽位），按位置存该请求的 Token ID。
- `page_table`：每行记录该请求每个位置对应的 KV Cache 页位置。
- `input_mapping = (token_mapping, positions)`：对本轮要算的每个 Token，给出它所属请求的 `table_idx` 和列位置 `position`；`batch.input_ids = token_pool[input_mapping]` 就能把分散存储的 Token 拼成本轮输入。
- `output_mapping = (req_mapping, write_positions)`：对本轮每个请求，给出写回 `token_pool` 的行号和列位置（生成新 Token 的位置）；`_forward()` 用它将 `next_tokens_gpu` 写回池子，供后续 Decode 使用。


## 三、为什么拆成多个进程

多进程的目标是：**让不同请求、不同阶段重叠执行**，而不是把每个模块都硬拆成进程。

- **让组件重叠工作**：请求 A 正在生成时，请求 B 的长 Prompt 可以在 Tokenizer 中分词，Scheduler 同时推进 A 的 Decode，避免 GPU 等 CPU 提交任务。
- **组织多卡协同**：张量并行时每张 GPU 保存部分权重，各 Worker 执行对应计算并通过集合通信交换结果；它们必须步调一致，不能各自挑请求。
- **按瓶颈扩容**：如果瓶颈在输入分词，可增加 Tokenizer Worker；如果瓶颈已经在 GPU，增加 Tokenizer 只会让队列更长，因此要先观察时间花在哪一段。
- **明确通信与排查边界**：跨进程消息（ZMQ）和集合通信让问题可按 `uid` 和日志分段定位，但不能自动提供故障恢复；进程退出仍可能丢失状态。

**多进程也有成本**：消息传递、序列化、初始化、状态同步都有开销；多进程不会消除单条请求内部的依赖，也不能替代单卡/单请求自身的优化。

## 四、与真实 SGLang 的对应关系

| 站点 | mini-sglang | 真实 SGLang（`python/sglang/srt/`） |
|---|---|---|
| 前台 | `server/api_server.py` | `entrypoints/http_server.py` + `managers/tokenizer_manager.py` |
| tokenizer | `tokenizer/server.py` | `managers/tokenizer_manager.py` |
| scheduler | `scheduler/scheduler.py` | `managers/scheduler.py`（`event_loop_normal` / `event_loop_overlap`） |
| engine | `engine/engine.py` | `managers/tp_worker.py` + `model_executor/model_runner.py` |
| detokenizer | `tokenizer/detokenize.py` | `managers/detokenizer_manager.py` |
| 站间通信 | ZMQ | ZMQ |

SGLang 还额外处理 LoRA、权重更新、多模态输入等，代码量更大。初读时先跟普通文本请求，沿消息类型找处理位置，暂时跳过其他分支。



## 五、测试题

**概念章节问题**

1. **合上文章，画出请求从进入到返回的完整链路，标注各组件的输入、输出，以及三次主要的表示转换。**

   - API Server 接收请求 → Tokenizer 分词 → Scheduler 调度、Engine 计算 → Detokenizer 反分词 → API Server 流式返回。
   - 三次主要转换：文本→token ids→next token→增量文本。
   - 如图所示：

   ![一条请求的完整链路与内部生成循环](images/ch5-request-journey-user.jpg)

2. **在图上标出生成循环，说明 scheduler 和 engine 分别负责什么，以及它们是否必须位于不同进程**

   - Scheduler 管理队列、KV Cache 容量、前缀缓存匹配、batch 与 token 预算；Engine 执行模型前向、采样和 GPU 计算。不一定要分进程，minisgl 在同一进程；分进程主要出现在跨节点部署场景。如上图所示。

3. **为什么 detokenizer 需要保留每条请求的状态？逐 token 独立解码可能出现什么问题？**

   - UTF-8 字符可能跨多个 Token，逐 Token 独立解码可能出现 `�` 或不完整文本；还要在多请求交错时按 `uid` 拼回正确请求。

4. **用户中途断开连接时，前台和调度器分别需要处理什么？**

   - 前台检测到连接断开后发送取消消息，Tokenizer 转发给调度器；Scheduler 从等待队列和运行集合中取消该请求，释放 KV Cache、table 等资源，避免继续计算浪费资源。

5. **Tokenizer 与 scheduler 分成两个进程有什么收益？为什么多进程仍然需要考虑通信成本？**

   - 收益：输入分词与 GPU 调度可以重叠，也能单独增加 Tokenizer 数量；因为多进程涉及到：ZMQ 消息、序列化和同步开销。

**代码走读章节问题**

1. **在源码中找到创建请求标识、发送 TokenizeMsg、接收 UserReply 的位置，确认同一条请求如何关联这些消息**

   - `api_server.py: v1_completions()` 中 `uid = state.new_user()` 创建；`TokenizeMsg`、`UserMsg`、`DetokenizeMsg`、`UserReply` 都携带 `uid`；`listen()` 按 `uid` 写入 `ack_map` 并 set `event_map`，通过上述路径，在整个过程中都能通过uid做关联。

7. **对照 _schedule_next_batch 与 _forward，指出哪部分决定“算谁”，哪部分调用 engine**

   - `_schedule_next_batch()` 决定本轮算哪些请求（Prefill 优先，否则 Decode）；`_forward()` 取 `batch.input_ids` 后调用 `engine.forward_batch()`。

8. **在流式请求未结束时中断客户端，沿 AbortMsg 的处理路径查找请求取消与资源释放逻辑**

   - 客户端断开后，前台发出取消消息，Tokenizer 将其转发给 Scheduler；Scheduler 收到后从 Prefill / Decode 管理器中移除请求，并释放对应的 table 项与 KV Cache 资源。

9. **找到生成长度上限与 EOS 的判断位置，再找到将结束状态转成 data: [DONE] 的位置。**

   - Scheduler 的 `_process_last_data()` 判断 `not req.can_decode`（达到最大长度）或生成 EOS，把 `finished=True` 写入 `DetokenizeMsg`；
   - Detokenizer 返回 `UserReply(finished=True)` 后，前台结束流式响应并发送 `data: [DONE]`。

## 七、实验：观察请求链路与中途取消

**思路**：使用 task4 已配置好的 `minisgl` 环境启动服务，先发一个正常流式请求观察完整链路，再模拟客户端中途断开，检查服务是否仍能正常处理后续请求。

**启动与观察命令**：

```bash
conda activate minisgl
cd ~/mini-sglang
python -m minisgl \
  --model "Qwen/Qwen3-0.6B" \
  --model-source modelscope \
  --host 0.0.0.0 --port 1919 \
  --num-tokenizer 1 \
  --cuda-graph-max-bs 32 \
  --memory-ratio 0.7 \
  2>&1 | tee /tmp/minisgl.log
```

```bash
# 新开一个 bash
ps -ef | grep -E 'minisgl|python' | grep -v grep
grep -E 'Tokenize server|Scheduler is ready|API server is ready|Uvicorn running' /tmp/minisgl.log
```

![进程与启动日志](images/ch5-exp-process-ready.png)

*图：主进程 + 3 个 Worker 子进程，以及 Tokenizer / Scheduler / API Server 就绪日志*

正常流式请求：

```bash
curl -N -s -w "\nTTFB=%{time_starttransfer}s Total=%{time_total}s\n" \
  http://127.0.0.1:1919/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "和我一起说task5结束快乐。/no_think"}],
    "max_tokens": 128,
    "temperature": 0,
    "stream": true
  }'
```

![正常流式请求返回片段](images/ch5-exp-stream-start.png)

*图：流式请求返回的 SSE 分块*

![正常请求结束与耗时](images/ch5-exp-stream-end.png)

*图：流式请求结束（`[DONE]`）与 TTFB / Total*

中途取消后查看日志：

![服务日志中的取消与后续请求](images/ch5-exp-cancel-log.png)

*图：日志出现 `Aborting request for user 3 / 8`，随后仍继续处理 200 OK 请求*

**结果记录**：

| 观察项 | 记录 |
|---|---|
| 启动后的子进程 | 主进程 API Server + 3 个 multiprocessing 子进程（Scheduler、Tokenizer、Detokenizer）；`--num-tokenizer 1` 时 Tokenizer 与 Detokenizer 分开 |
| 日志中的就绪信息 | `Tokenize server 0/1 is ready`、`Scheduler is ready`、`API server is ready`、`Uvicorn running` |
| 正常请求是否逐 chunk 返回 | 是，SSE `data:` 分块返回，最后 `finish_reason: "stop"` 和 `[DONE]` |
| 正常请求 TTFB / Total | TTFB ≈ 2.9 ms，Total ≈ 196 ms（128 tokens） |
| 中途取消后日志是否正常 | 出现 `FrontendAPI WARNING Aborting request for user 3 / 8`，无异常堆栈，随后 `Scheduler is idle` |
| 取消后再次请求是否成功 | 是，后续短请求仍返回 200 OK（TTFB ≈ 2.9 ms，Total ≈ 50 ms） |
| 结论 | 请求全链路跑通；客户端断开能触发取消流程，服务保持正常并继续处理新请求 |



## 参考资料

- [DataWhale zero-to-sglang：第 2 章 一个请求的旅程](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part2/%E7%AC%AC2%E7%AB%A0_%E4%B8%80%E4%B8%AA%E8%AF%B7%E6%B1%82%E7%9A%84%E6%97%85%E7%A8%8B.md)
- [DataWhale zero-to-sglang：第 2 章 一个请求的旅程（代码走读）](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part2/%E7%AC%AC2%E7%AB%A0_%E4%B8%80%E4%B8%AA%E8%AF%B7%E6%B1%82%E7%9A%84%E6%97%85%E7%A8%8B_%E4%BB%A3%E7%A0%81.md)
- [mini-sglang 官方仓库（参考提交 9a91cfa）](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2)
- [mini-sglang：launch.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/launch.py)
- [mini-sglang：scheduler.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py)
- [mini-sglang：engine.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py)
- [mini-sglang：detokenize.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/tokenizer/detokenize.py)
- [SGLang 官方仓库](https://github.com/sgl-project/sglang)
