# 第 13 课 — 实现与实验（Implementation & Experiments）

[English](13-Implementation-Experiments.md) | [简体中文](13-Implementation-Experiments.CN.md)

[目录](README.CN.md) · [← 12](12-Inference-KV-Cache.CN.md) · [14 →](14-Technical-Interview.CN.md)

## 概览（Overview）

这是 LLM 章节综合实验：构建一个小型 GPT 风格因果语言模型，理解每个组件，在受控语料上训练，分别使用有无 KV Cache 的生成路径，并形成真实工程报告。先尝试独立实现对应组件，再使用本目录经过测试的参考实现。它是学习模型，不是预训练基础模型。

## 为什么要学（Motivation）

框架可能隐藏错误因果掩码、标签移位、头维度排列或缓存偏移，直到系统出错。小模型让这些问题可观察。面试中不仅要展示代码跑通，还要解释为什么函数正确、如何验证、哪些性能结论有证据。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 建立环境、数据边界与 Baseline。
2. 逐步实现 Tokenizer、Embedding、Attention、Decoder Block。
3. 连接 LM Head、移位损失与训练循环。
4. 实现采样和缓存生成。
5. 分别设计正确性、质量、性能实验。
6. 提交可复现报告并答辩局限性。

## Part 1 — 环境与项目契约

使用下方运行方法安装依赖。fundamentals.py 是共享参考实现，现有测试与实验作为独立验证辅助。先在临时模块实现自己的版本，不要直接修改参考实现，直到自己的版本通过相同不变量（invariants）。先用 CPU，GPU 可选。固定种子，记录 Python/PyTorch/NumPy 版本、设备、数据类型、线程数、模型配置。

模型输入为整数 ID [B,T]，输出 logits $`[B,T,V]`$。采用无 Padding 序列、因果 Attention、固定模型宽度、Pre-RMSNorm、RoPE、GQA、共享输出权重。TinyLM 参考实现包含这些机制，但不包含生产 Tokenizer、滑动窗口、分页分配、批处理调度器或模型服务器。

```mermaid
flowchart TD
 A["Training text"] --> B["Fit tokenizer on training split"]
 B --> C["Encode train and held-out text"]
 C --> D["Embedding"]
 D --> E["Causal attention + FFN blocks"]
 E --> F["LM head"]
 F --> G["Shifted cross-entropy"]
 G --> H["Backprop + optimizer"]
 H --> E
 F --> I["Generation and KV-cache tests"]
```

## Part 2 — 数据集与 Tokenizer

先切分原始文档，再拟合 Tokenizer。如果随机切分彼此重叠的 token 窗口，可能将几乎相同前缀泄漏到验证集。训练和验证使用同一 Tokenizer。以下玩具语料故意使用重复语法模式，降低实验开销，并非语言理解基准。

```python
from fundamentals import ByteBPE

train_docs = [
    "the cat likes milk\n", "the dog likes water\n",
    "the cat drinks water\n", "the dog drinks milk\n",
]
dev_docs = ["the cat likes water\n", "the dog drinks water\n"]
tokenizer = ByteBPE(train_docs, num_merges=12)
vocab_size = len(tokenizer.vocab)
assert tokenizer.decode(tokenizer.encode(dev_docs[0])) == dev_docs[0]
```

Tokenizer 有字节兜底。真实大语料只用训练文档拟合，按来源切分，明确 BOS/EOS 边界与特殊 ID。本例使用换行文本和独立文档窗口，不含专门的 EOS。解释神经模型提升之前，可用兼容的分词和计分定义比较原有 bigram.py Baseline。不同 Tokenizer 的困惑度不能当成同一个指标直接比较。

## Part 3 — 逐组件构建模型

### Stage A：Embedding

实现 E[ids] 查表。完整表有 V 行、d 列，B 条各长 T 的 ID 序列变为：

```math
I\in\{0,\ldots,V-1\}^{B\times T},\qquad
X=E[I]\in\mathbb{R}^{B\times T\times d}.
```

验证重复 ID 和第 03 课的独热矩阵乘法。PyTorch 的 nn.Embedding 管理梯度。先用确定性小表测试，再使用随机权重。

### Stage B：Causal Attention

先实现 NumPy 单头参考版本。计算 QK 转置乘积、缩放、下三角掩码、减去逐行最大值、归一化，再聚合 V。对比 causal_attention 和 torch.nn.functional.scaled_dot_product_attention。不要跳过未来 Value 扰动测试：即使形状正确，该测试也能检测掩码方向反转。

扩展多头和 GQA。宽度 $`d=32`$、4 个查询头、2 个 KV 头，头宽为 8。Q 为 $`[B,4,T,8]`$，紧凑 K/V 为 $`[B,2,T,8]`$。正确扩展或分组。Attention 后转回 $`[B,T,4,8]`$，合并为 $`[B,T,32]`$。RoPE 根据位置旋转 Q/K，不旋转 V。

### Stage C：Decoder Block

实现第 07 课的两条残差分支。增加零输出分支的恒等测试、输出形状与因果独立性测试。门控 FFN 中间宽度为 m，Gate/Up 升至 m，Down 返回 d。

```math
X_1=X+\operatorname{Attn}(\operatorname{RMSNorm}(X)),
\qquad
X_2=X_1+\operatorname{FFN}(\operatorname{RMSNorm}(X_1)).
```

用 nn.ModuleList 堆叠两个 Block，添加最终 RMSNorm 和 LM Head。输出与输入嵌入共享同一个参数对象，检查词表输出形状。这些步骤对应 fundamentals.py 的 Attention、Block、TinyLM。将它们作为对照实现，而不是自己实现正确的证明。

## Part 4 — 训练模型，再测留出损失

长度 $`T+1`$ 的窗口，前 T 个 token 为输入，后 T 个为移位标签。损失是正确标签的平均负对数概率。以下集成例构造等长窗口，不跨文档边界。验证文档在拟合 Tokenizer 前留出，故意与训练文档相似，无法评估广泛泛化能力。

```python
import math
import torch
from fundamentals import TinyLM, next_token_loss

torch.manual_seed(7)
torch.set_num_threads(1)

def windows(docs, length=4):
    rows = []
    for doc in docs:
        ids = tokenizer.encode(doc)
        rows.extend(ids[i:i+length+1]
                    for i in range(len(ids)-length))
    if not rows:
        raise ValueError("No windows: reduce length or merge count")
    return torch.tensor(rows, dtype=torch.long)

train = windows(train_docs)
dev = windows(dev_docs)
model = TinyLM(vocab=vocab_size, width=32,
               query_heads=4, kv_heads=2, layers=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

def evaluate(data):
    model.eval()
    with torch.no_grad():
        loss = next_token_loss(model, data).item()
    return loss, math.exp(loss)

before = evaluate(dev)
for step in range(80):
    model.train()
    optimizer.zero_grad()
    loss = next_token_loss(model, train)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if (step + 1) % 20 == 0:
        print(step + 1, loss.item(), evaluate(dev))
print("dev before:", before, "dev after:", evaluate(dev))
```

将本段与前面的 Tokenizer 代码合并成一个脚本。打印值依赖环境与初始化，不预先假设结果。训练窗口之间存在重叠，但不会跨 train/dev 边界。严谨实验应采用更大的独立语料、更长上下文、按计分 token 加权的留出损失、多个种子，以及调参过程中未接触的最终测试集。

## Part 5 — 实现 Generation

生成先消费 Prompt 一次，选择下一 token，再于下一步消费它。推理使用 eval 模式并关闭梯度记录。以下定长生成器故意没有 EOS 逻辑，因为玩具 Tokenizer 无特殊 EOS ID。生产服务必须实现模型特定停止条件。未训练或训练不足的字节模型可能生成无效 UTF-8，应查看 ID 并显式处理解码错误。

```python
@torch.inference_mode()
def generate(model, prompt_ids, steps=8, use_cache=True):
    if not prompt_ids or steps < 0:
        raise ValueError("Nonempty prompt and nonnegative steps required")
    model.eval()
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    if steps == 0:
        return ids[0].tolist()
    logits, cache = model(ids)
    for i in range(steps):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if i + 1 == steps:
            break
        if use_cache:
            logits, cache = model(nxt, past=cache)
        else:
            logits, cache = model(ids)
    return ids[0].tolist()

prompt = tokenizer.encode("the cat ")
cached = generate(model, prompt, use_cache=True)
full = generate(model, prompt, use_cache=False)
# Greedy sequences usually agree; near-tied logits can differ
# by floating-point rounding. Logit parity is the stronger test.
print("cached IDs:", cached, "full IDs:", full)
raw = b"".join(tokenizer.vocab[i] for i in cached)
print(raw.decode("utf-8", errors="replace"))
```

随后实现第 10 课 Temperature 和 Top-p。随机比较应使用相同随机抽样或比较概率分布，独立采样的字符串不是正确性测试。缓存不变量要求同样权重与输入下比较对应位置 logits。

## Part 6 — 实验：分别回答三个问题

**正确性（Correctness）：** 实现是否符合数学契约？运行共享测试，再对自己的实现增加测试。验证 Tokenizer 往返、Embedding 查表、Attention 形状和掩码、RoPE 相对偏移、权重共享、标签移位、非零梯度、完整与缓存 logits。根据 dtype 选择绝对与相对误差容限，记录第一个不一致位置。

**质量（Quality）：** 训练是否改善独立样本预测？在固定分词下跟踪留出 NLL 与 PPL。计分可比时对照 Bigram 和 Neural Model。训练损失降低或一段生成文字流畅不能证明泛化。画出 train/dev 曲线并分析失败样本。

**性能（Performance）：** 在本环境中缓存是否减少重复计算与实际时间？现有 experiments.py 使用固定序列、32 token Prefill、64 步回放。每层投影位置数：

```math
N_{\mathrm{cached}}=32+64=96,\qquad
N_{\mathrm{full}}=32+\sum_{t=33}^{96}t=4160.
```

两层、单批次、2 KV 头、头宽 8、96 个缓存位置、float32：

```math
M=2(1)(2)(96)(2)(8)(4)=24{,}576\ \text{bytes}.
```

一次只改变一个因素（上下文长度、KV 头数、支持时改变 dtype），报告预热、重复次数、中位数和分布。缓存/无缓存使用相同模型和 ID。CPU 拼接缓存可能在短序列更慢，应测量而非假设。不能将此视为生产 GPU 吞吐基准。

| 实验 | 控制变量 | 证据 |
| --- | --- | --- |
| Full vs Cached | 权重、ID、dtype | 最大 logits 误差、首次偏差 |
| Context Sweep | 模型、批次、设备 | 回放中位数、p95 延迟、载荷 |
| KV Head Sweep | 宽度、层数、token 数 | 载荷与公式、模型内一致性 |
| Training | Train/Dev 切分、分词、种子 | 留出 Loss、PPL、失败分析 |

## Part 7 — 交付与验收

提交自己的实现、小型数据集说明、运行命令、单元测试、真实基准表、解释设计选择的报告。至少记录一个排查过的错误及发现它的不变量。未运行实验标记未运行。下方历史实测数据来自此前实验版本，并非新版教学样例的重新测量。

完成门槛：不看笔记解释各张量形状，复算双 token Attention，因果与缓存一致性测试通过，区分训练损失与留出证据，计算内存，能够有证据地排查性能回归。随后进行第 14 课英文项目答辩。本章项目为后续 AgentForge 做准备，不替代完整 Agent Capstone。

## 工程实践

修改前先运行下方测试和实验。随后一次只改变一个因素，如序列长度或 KV 头数，换种子复跑，并报告延迟分布及环境。实验未实现 padding、分页分配、真实服务排队或分布式执行。缓存通过拼接增长，因此会复制旧状态。CPU 中位数测的是回放循环，不能推算 GPU 服务尾延迟或部署吞吐量。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

### 运行方法

在本章目录运行，需要 Python 3.10+。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python experiments.py
```

### 实测结果

14 项测试通过，其中 5 项为原有 bigram 测试。对每种 KV 头数，两个路径分别计时 8 次并报告中位数。

```text
Darwin arm64, torch=2.15.0, numpy=2.5.5
'banana banana': bytes=13, tokens=1
'中文 banana': bytes=13, tokens=8
KV heads=1: bytes=12288, max_abs=7.63e-06, prefix_recompute_ms=29.71, cached_ms=15.99
KV heads=2: bytes=24576, max_abs=7.63e-06, prefix_recompute_ms=29.85, cached_ms=15.89
KV heads=4: bytes=49152, max_abs=7.63e-06, prefix_recompute_ms=29.68, cached_ms=15.79
Repeated-sequence training loss: 38.7890 -> 0.0001
```

分词示例之一来自训练语料，其中 token 数只用于展示语料偏好。训练损失来自同一重复序列，未衡量泛化。缓存优势来自这个 CPU 设置和模型，且按 KV 头缩减的有效载荷可由公式解释。

## 新版教学示例复测记录（Verified Example Run）

本轮在 Linux CPU、PyTorch 2.10.0+cpu、NumPy 2.3.5、单线程下，运行第 10–13 课的教学代码。参考实现 fundamentals.py 的本地 Git blob SHA 与远端一致（1f9d7b76a59903a7004c218522e778a811f4de74）。由于环境无法直接克隆 GitHub，此次将教学片段复制到一个本地验证脚本运行，未重新执行完整仓库测试套件或 GPU 基准。

| 验证项 | 本次观察 |
| --- | --- |
| Lesson 10：Top-p=.9 采样 | 10,000 次频率 [0.737,0.263,0]，第三个候选正确被排除 |
| Lesson 11：DPO loss | 0.474076986；chosen score 梯度 -0.188770339 |
| Lesson 12：完整与分块 logits | 最大绝对差 7.62939453125e-6；一致性断言通过；KV 载荷 1280 字节 |
| Lesson 13：数据窗口 | Train [30,5]，Dev [15,5] |
| Lesson 13：缓存与完整 Greedy 生成 | 相同 ID 序列（该次运行） |

| Training step | Train NLL（更新前） | Dev NLL（更新后） | Dev PPL |
| ---: | ---: | ---: | ---: |
| 0 | — | 29.758137 | 8.39063e12 |
| 20 | 1.590455 | 1.530395 | 4.620002 |
| 40 | 0.225182 | 0.259692 | 1.296531 |
| 60 | 0.210582 | 0.284627 | 1.329267 |
| 80 | 0.208868 | 0.298326 | 1.347600 |

在本次小语料实验中，训练损失继续下降，但验证损失在第 40 步后上升。这是分析过拟合的信号，不是大规模泛化结论。初始 NLL 很高，可能受随机初始化及共享输出权重的 logits 尺度影响。观察单次结果不能代替多种子、独立测试集及 Baseline 对照。历史性能数字与本轮功能验证仍需分别解释。

## 课程总结（Summary）

Mini GPT 由 Tokenizer、Embedding、因果 Attention、Decoder Blocks 和 LM Head 组成。移位交叉熵与反向传播负责训练，采样与 KV 复用负责生成。正确性、质量、速度需要不同证据。可复现的小实验比没有依据的生产规模宣称更有价值。

## 知识检查（Knowledge Checks）

1. 为什么只用训练数据拟合 Tokenizer？
2. 扰动未来 Token ID 时应发生什么？
3. 为什么未训练模型也可能通过完整与缓存一致性测试？
4. 为什么训练 Loss 接近零而验证 Loss 仍可能很高？
5. 声称生产 Serving 加速之前，还需要什么证据？

## 面试题

1. 短提示下缓存基准测试比基线更慢，重做设计前应检查什么？

[参考答案](Interview-Answers.CN.md#lesson-13)

## 一手参考资料

- [PyTorch testing documentation](https://docs.pytorch.org/docs/stable/testing.html)
- [PyTorch benchmark utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
