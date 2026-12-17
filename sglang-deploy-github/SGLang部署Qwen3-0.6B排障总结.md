# Task1:SGLang 部署 Qwen3-0.6B 排障总结
课程学习：https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part0/Part0-%E9%83%A8%E7%BD%B2%E4%BD%A0%E7%9A%84%E7%AC%AC%E4%B8%80%E4%B8%AASGLang%E6%9C%8D%E5%8A%A1.md
## 环境背景

- GPU：智算云厂商提供的NVIDIA RTX 4090，24G 显存，驱动 590.48.01，CUDA 架构 sm_89
- Python：conda env `sglang`，Python 3.12
- torch：2.14.1+cu130（pip 安装，头文件与运行库位于 `site-packages/nvidia/cu13/`）
- nvcc：原为 conda 的 13.5，后降为 13.0
- 模型：Qwen3-0.6B，经 ModelScope 下载至 `~/.cache/modelscope`

## 总结

本次目标是用 SGLang 部署 Qwen3-0.6B模型，并通过 OpenAI 兼容接口提供推理服务。
使用了两种启动方式：triton后端和完整 flashinfer 方案，均已经可用。
核心卡点：**由于使用了青云的CUDA 工具链，与 pip 安装的 torch cu130 wheel 不是一致。前者把 nvcc装在 `env/bin`，后者把头文件和运行库放在 `site-packages/nvidia/cu13/` 下，而 SGLang 与 flashinfer 的 JIT 编译脚本默认只搜索 `env/lib64` 和 `env/include`，导致服务出现问题。

## 部署过程
### 1. 环境准备

```bash
conda activate sglang              # Python 3.12 环境
uv pip install modelscope          # 供 ModelScope 下载使用
export SGLANG_USE_MODELSCOPE=true  # 同时写入 ~/.bashrc 或启动脚本
```

### 2. 准备模型

- 自动下载：启动参数直接写 --model-path Qwen/Qwen3-0.6B，模型会经 ModelScope 下载到 ~/.cache/modelscope，首次约 1.5G。

### 3. 启动服务

快速验证方式（完全绕开 flashinfer 编译，由于nvcc版本不对，因此前期快速验证，使用了以下命令）：

```bash
python -m sglang.launch_server --model-path /root/models/Qwen3-0.6B \
  --host 0.0.0.0 --port 30000 \
  --attention-backend triton --sampling-backend pytorch 2>&1 | tee /tmp/sglang.log
```

完整 flashinfer 方式（补齐环境后使用了以下命令）：

```bash
python -m sglang.launch_server --model-path /root/models/Qwen3-0.6B \
  --host 0.0.0.0 --port 30000 2>&1 | tee /tmp/sglang.log
```

判断服务是否就绪：日志出现 The server is fired up and ready to roll。

![服务就绪日志（The server is fired up and ready to roll）](images/image_1797261010728_0.png)

### 4. 调用验证

```bash
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用一句话介绍一下你自己。"}],
    "max_tokens": 512
  }'
```

![curl 调用返回结果](images/image_1797260952660_0.png)

通过vim，写入以下内容：

```python
import openai

client = openai.Client(base_url="http://127.0.0.1:30000/v1", api_key="None")

response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "列举 3 个国家和它们的首都。"}],
    max_tokens=512,
)
print(response.choices[0].message.content)
```

![Python 客户端调用返回结果](images/image_1797260988371_0.png)

## 三、遇到的问题与解决

| 序号 | 现象或报错 | 根因 | 解决方法 |
|---|---|---|---|
| 1 | 启动后无日志、显存占用 0、端口未监听 | `SGLANG_USE_MODELSCOPE` 只在当时 shell 生效，换终端后丢失，进程转而连接 HuggingFace 而挂起 | 检查 `/proc/<pid>/environ`；或者先下载模型 |
| 2 | `cuda_toolkit.h:41: "CUDA compiler and CUDA toolkit headers are incompatible"` | conda 的 `nvcc` 是 13.5，torch cu130 头文件是 13.0，flashinfer 内置 CCCL 校验拒绝混用 | 临时用 triton 后端绕过，跑通后又安装 `cuda-nvcc` 13.0 与头文件对齐 |
| 3 | `ld: cannot find -lcudart` | JIT 编译只搜索 `env/lib64`（当时该目录不存在），真实库在 `site-packages/nvidia/cu13/lib/libcudart.so.13` | 创建 `env/lib64` 并软链 `libcudart.so` 与 `libcudart.so.13`，同时加入 `LD_LIBRARY_PATH` |
| 4 | `ld: cannot find -lcuda` | `libcuda.so` 属于驱动，系统通常只有带版本文件，而 `lib64/stubs` 目录为空 | 把 `/usr/lib/x86_64-linux-gnu/libcuda.so` 软链到 `env/lib64/stubs/libcuda.so` |
| 5 | `fatal error: curand.h: No such file or directory` | cu13 头文件目录不在 `nvcc` 的 include 搜索路径中 | 把 `nvidia/cu13/include/curand*.h` 软链进 `env/include/` |

> 每次补齐库或头文件后，都需要先清理编译缓存 `rm -rf /root/.cache/sglang/.cache/flashinfer` 再重启
