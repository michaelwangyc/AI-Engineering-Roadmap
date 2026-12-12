# 第 12 课 — 大语言模型推理与 KV 缓存（LLM Inference & KV Cache）

[English](12-Inference-KV-Cache.md) | [简体中文](12-Inference-KV-Cache.CN.md)

[目录](README.CN.md) · [← 11](11-Training-Alignment.CN.md) · [13 →](13-Implementation-Experiments.CN.md)

## 概览（Overview）

训练学习权重，推理（Inference）利用权重生成输出。本课追踪请求从 Prompt 序列化、预填充到逐 token 解码，推导 KV Cache 为什么减少重复计算、仍有哪些开销，并介绍 Agent/RAG 工程相关的服务优化和性能度量。

## 为什么要学（Motivation）

Agent 变慢可能来自长 Prompt、模型生成、排队、工具调用或重试。理解推理可区分这些来源，还能帮助管理上下文预算、选择模型，分析吞吐、延迟与内存，而不是认为增加服务器一定能解决问题。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 追踪 Prefill、首次采样与后续 Decode。
2. 推导缓存 Attention 和复杂度区别。
3. 计算随序列增长的缓存形状、内存。
4. 比较 Batching、Paging、Prefix Reuse、FlashAttention、Speculative Decoding。
5. 正确测量 TTFT、ITL、TPOT、Throughput 与成本。
6. 验证完整与缓存路径一致性，排查故障。

## Part 1 — 从 Prompt 到文字的请求执行

服务按模型模板将消息、工具定义、检索文档序列化，Tokenizer 映射为 ID。模型处理 Prompt，产生最后位置的 logits，Sampler 选择新 token。遇到 EOS 或其他停止条件则结束，否则新 token 进入下次前向。

对于三 token Prompt [a,b,c]，Prefill 处理位置 0、1、2，产生选出 d 的 logits。此时 d 已被采样，但 d 自己的 K/V 不一定已进入缓存。下一次前向消费位置 3 的 d，将其 K/V 追加，产生 e 的 logits。再消费 e 预测 f。区分采样和消费可避免缓存长度差一的错误。

| 阶段 | 消费的输入 | 前向结束后缓存位置 | 选择下一 token |
| --- | --- | --- | --- |
| Prefill | a,b,c | 0,1,2 | d |
| Decode 1 | d | 0,1,2,3 | e |
| Decode 2 | e | 0,1,2,3,4 | f |

Prefill 对已知 Prompt 的位置并行计算，同时保持因果掩码。Decode 在新生成 token 之间顺序执行，不过每步内部矩阵计算可并行，也可以与其他请求组成批次。服务可流式发送 token 片段，但网络 Chunk 不一定与模型 token 一一对应。

## Part 2 — KV Cache 为什么在数学上成立？

第 l 层每个隐藏行产生 Q、K、V 投影。因果 Decoder 不能读取未来 token，因此在位置及注意力语义一致、确定性前向的理想条件下，追加新 token 不会改变旧隐藏行。各层旧 K/V 投影均可复用。

设 $`K_{\mathrm{old}}`$、$`V_{\mathrm{old}}`$ 保存前 n 个位置。仅为新行计算 $`q_{\mathrm{new}}`$、$`k_{\mathrm{new}}`$、$`v_{\mathrm{new}}`$，再追加：

```math
K_{\mathrm{all}}=[K_{\mathrm{old}};k_{\mathrm{new}}],
\qquad V_{\mathrm{all}}=[V_{\mathrm{old}};v_{\mathrm{new}}].
```

新查询对允许的键执行注意力：

```math
o_{\mathrm{new}}=\operatorname{softmax}\left(
\frac{q_{\mathrm{new}}K_{\mathrm{all}}^\top}{\sqrt{d_h}}\right)V_{\mathrm{all}}.
```

完整因果历史中，单个新 token 可读所有缓存键和自己的键。若一次消费多个新 token，需要考虑位置偏移的因果掩码；局部 Query 行号零不一定是绝对位置零。

简单单头例：两个旧标量 Key 为 [1,2]，Value 为 [10,20]，新 Query 为 1、Key 为 3、Value 为 30。头宽为 1，分数 [1,2,3]：

```math
p=\frac{[e^1,e^2,e^3]}{e^1+e^2+e^3}
\approx[0.090031,0.244728,0.665241].
```

```math
o\approx0.090031(10)+0.244728(20)+0.665241(30)=25.752104.
```

若旧表示不变，重算旧 K/V 得到相同结果。缓存的不是之前的注意力权重；标准未来解码通常也不用保存 Query。新 Query 会对同一旧 Key 产生不同分数。RoPE 的缓存 Key 应已经按原位置旋转。

## Part 3 — 复杂度：缓存节省什么、不节省什么

稠密注意力中，序列长度 n、头宽 $`d_h`$，完整前缀重算的每头分数及聚合开销为 $`\mathcal O(n^2d_h)`$，还要重做旧投影和 FFN。只有一个新查询、n 个键时，注意力部分为 $`\mathcal O(nd_h)`$，另加新 token 投影及 FFN。缓存消除了重复的历史计算，却不能消除历史读取。

Prompt 有 P 个 token、后续消费 N 个 token，示意注意力算术量：

```math
C_{\mathrm{recompute}}\propto P^2+\sum_{i=1}^N(P+i)^2,
\qquad
C_{\mathrm{cached}}\propto P^2+\sum_{i=1}^N(P+i).
```

这省略常数、投影成本和硬件调度，不是延迟预测。P=3、N=2，完整重算长度 3、4、5，每头稠密分数元素为 9+16+25=50；缓存方式为 9+4+5=18。三角内核可能跳过掩码元素；此例比较矩形稠密分数规模。

长 Prompt 的 Prefill 往往有大量矩阵乘法；小 Batch Decode 每 token 计算相对少却要读取权重和缓存，可能受内存带宽限制。这些是常见情况，而非普适定律。需要根据真实加速器、Batch、序列长度及内核测量。

## Part 4 — KV Cache 内存

B 条等长序列、L 层、每条 T 个缓存 token、$`H_{kv}`$ 个 KV 头、头宽 $`d_h`$、每标量 s 字节。每层 K 和 V 分别有 $`B\times H_{kv}\times T\times d_h`$ 元素：

```math
M_{\mathrm{KV}}=2BLTH_{kv}d_hs.
```

32 层、8 KV Head、头宽 128、FP16、单序列：

```math
M_{\mathrm{token}}=2(32)(8)(128)(2)=131{,}072\ \text{bytes}=128\ \text{KiB}.
```

4096 token：

```math
M_{\mathrm{KV}}=4096(128\ \text{KiB})=512\ \text{MiB}.
```

16 条等长活跃序列为 8 GiB；8192 token 时翻倍。不等长序列将 BT 换成所有缓存长度之和，共享前缀与分页也会改变实际分配内存。设置并发上限前还要计入权重、临时激活、碎片、工作区和生成增长预留。

32 Query Head、8 KV Head 相对于同层数、头宽的 32 KV Head MHA，缓存载荷为四分之一。降低 KV 精度改变 s，也可能影响准确率及内核兼容性。不能直接拿 Query Head 数估算 GQA 缓存。

## Part 5 — 服务优化机制

静态批处理（Static Batching）将请求分组一起处理，常要等待整组结束。动态请求批处理（Dynamic Batching）在短时间窗口积累任务。连续批处理（Continuous / Iteration-level Batching）允许每个生成步骤之间移出结束序列、加入就绪序列，可提高利用率，但需要调度和内存管理，长 Prefill 也可能干扰 Decode 延迟。

PagedAttention 将 KV 组织成逻辑块与物理块，而非为每条序列预分配最大连续空间。它减少分配浪费并支持某些共享，不消除 KV 内容或改变精确注意力数学。最后一个未满页仍会浪费槽位。前缀缓存（Prefix Caching）跨请求复用兼容的已计算前缀，区别于请求内 KV Cache。仅文本一致不够：Token ID、模型/Adapter 状态、位置、注意力语义都需要兼容。必须执行租户授权与缓存隔离。

FlashAttention 分块计算并在线归一化，避免在高带宽内存物化完整分数矩阵。PagedAttention 解决 KV 分配及访问，两者解决不同问题，可以结合使用。

推测解码（Speculative Decoding）用草稿模型提出多个 token，目标模型批量验证。保持目标分布的一个精确采样变体中，候选由草稿分布 q 采样，接受概率：

```math
a(x)=\min(1,p(x)/q(x)).
```

若 q(x)=.6、p(x)=.3，接受概率为 .5。拒绝时从归一化正残差 $`[p-q]_+`$ 抽样；全部接受时，目标模型可额外产生一个 token。正确过程保持目标分布，不同于盲目接受草稿。速度取决于接受率、草稿成本与目标验证效率。贪心推测变体规则不同。

量化（Quantization）降低权重或 KV 精度，可改善带宽或容量，却有质量与内核约束。每个改动应独立测量。本课学习机制和 CPU 参考实现，不要求开发生产 GPU Kernel。

## Part 6 — 应用中的推理度量

设 $`t_0`$ 为请求开始、$`t_1`$ 为第一个可见生成 token 到达、$`t_N`$ 为最后一个到达、$`t_f`$ 为服务完成。$`N>1`$ 时：

```math
\begin{aligned}
\mathrm{TTFT}&=t_1-t_0,\\
\mathrm{ITL}_i&=t_i-t_{i-1},\quad i=2,\ldots,N,\\
\mathrm{TPOT}&=(t_N-t_1)/(N-1),\\
\mathrm{E2E}&=t_f-t_0.
\end{aligned}
```

TTFT（Time to First Token）是首 token 时间，ITL（Inter-Token Latency）是相邻 token 间隔，这里 TPOT 为首 token 后平均每 token 时间，具体测量约定可能不同。到达时刻 120、145、180 ms，完成 185 ms，则 TTFT=120 ms，ITL=25 和 35 ms，TPOT=30 ms，E2E=185 ms。单 token 回答没有首 token 后 TPOT。输出吞吐量为窗口中所有请求生成的 token 数除以墙钟时间，而非某个请求 TTFT 的倒数。

区分客户端端到端、服务器排队及计算时间。报告 Prompt/Output 长度、并发、p50/p95、超时、完成请求、硬件。高吞吐服务仍可能具有很差的单请求延迟。Agent 应记录模型调用、工具等待、检索、重试及每成功任务成本，不能把工具执行时间全部算作 LLM Inference。

## 综合实现与排错（Integrated Implementation）

TinyLM 支持每层 past K/V 并返回更新缓存。验证 eval 模式下完整前向与分段前向的 logits 一致：

```python
import torch
from fundamentals import TinyLM, cache_bytes

torch.manual_seed(7)
m = TinyLM(vocab=16).eval()
ids = torch.tensor([[1, 2, 3, 4, 5]])
with torch.no_grad():
    full, _ = m(ids)
    first, cache = m(ids[:, :3])
    second, cache = m(ids[:, 3:], past=cache)
    joined = torch.cat([first, second], dim=1)
assert torch.allclose(full, joined, atol=1e-5, rtol=1e-5)
print(cache_bytes(cache))
```

这是可运行练习而非已测量结果。观察各层紧凑 K/V 形状。再在临时副本破坏位置偏移或掩码，找到首次 logits 偏差后恢复一致性。性能测量要预热、重复运行、固定模型和 ID，并在必要时同步设备。使用缓存拼接的 CPU 实验不能代表分页 GPU Serving Engine。

## 工程实践

测量首 token 时间（TTFT，从客户端测量时含排队）、逐 token 间延迟（ITL）、端到端延迟，以及单位墙钟时间的输出 token 吞吐量。按提示长度、输出长度和负载报告 p50/p95，并计超时。结构化解码（structured decoding）用整个 token 片段推进解析器状态，仅在接受状态允许 EOS。实验中候选 ["abc","abd"] 在前缀 "a" 后允许 "bc" 和 "bd"，拒绝 EOS 与 "z"。语法约束保证语法范围内的合法性，数据及模式语义仍应验证。

阅读共享实现中的 `cache_bytes and constrained_greedy`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```


## 课程总结（Summary）

Prefill 处理已知 Prompt，Decode 消费生成 token 预测下一个。因果性允许缓存各层 K/V，减少重复前缀计算，但仍需读取历史。缓存载荷与层数、token、KV 头数及每元素字节数成比例。Continuous Batching、Paging、Prefix Reuse、FlashAttention、Speculative Decoding 优化不同环节。在实际负载中测量质量、延迟和成本。

## 知识检查（Knowledge Checks）

1. 四 token Prompt、选择两个输出 token，刚选出第二个时哪些 token 已消费？
2. 24 层、4 KV Head、头宽 128、8192 token、FP16，计算 KV 载荷。
3. 为什么 GQA 可提高并发却不一定降低 TTFT？
4. 比较 FlashAttention 与 PagedAttention。
5. TTFT 正常但长上下文 Decode p95 变差，如何排查？
6. 为什么语法合法输出仍可能不完整或语义不合法？

## 面试题

1. 减少 KV 头为什么可能提高服务容量但并未降低 TTFT？约束解码后仍出现非法 JSON 如何排查？

[参考答案](Interview-Answers.CN.md#lesson-12)

## 一手参考资料

- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [PagedAttention](https://arxiv.org/abs/2309.06180)
- [Speculative decoding](https://arxiv.org/abs/2211.17192)
- [XGrammar](https://arxiv.org/abs/2411.15100)
