# 第 09 课 — 现代大语言模型架构（Modern LLM Architecture）

[English](09-Modern-LLM-Architecture.md) | [简体中文](09-Modern-LLM-Architecture.CN.md)

[目录](README.CN.md) · [← 08](08-Positional-Encoding-RoPE.CN.md) · [10 →](10-LM-Head-Softmax.CN.md)

## 概览（Overview）

第 01–08 课已经建立了解码器的组件。本课比较完整模型如何组织这些组件、参数量与实际计算的关系，以及应用工程师怎样选择模型检查点（checkpoint）。注意区分架构、训练目标和服务策略。

## 为什么要学（Motivation）

检索编码器、生成式助手和视觉语言模型解决的问题不同。只看参数量或公开排行榜可能增加成本、降低任务可靠性。读懂模型配置可以估算内存、匹配分词器，并理解能力与限制。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 通过输入输出路径比较 Encoder-only、Decoder-only 和 Encoder-Decoder。
2. 追踪完整现代 Decoder，计算参数预算。
3. 理解 Dense 与 MoE，手算专家路由。
4. 理解量化、推理预算和多模态接口。
5. 在质量、延迟与成本约束下设计公平的模型选择实验。

## Part 1 — 三类 Transformer

编码器（Encoder）将序列转换为上下文向量。双向注意力允许每个有效位置读取前后位置。BERT 是例子；掩码语言建模（Masked Language Modeling）训练模型根据周围内容预测被遮蔽的 token。分类头可以使用池化后的表示，检索编码器可以将文本映射为向量，但不是所有 Encoder 都经过检索训练。

仅解码器（Decoder-only）使用因果自注意力。Prompt 与此前生成的 token 构成一个序列，输出层预测下一个 token。GPT 风格及 Llama 风格模型属于此类。Decoder 也能通过生成标签完成分类，但其原生生成目标与 Encoder 不同。

编码器—解码器（Encoder-Decoder）先编码来源序列，再由因果 Decoder 生成目标 token。交叉注意力（Cross-Attention）的 Q 来自目标，K/V 来自 Encoder 隐藏状态。T5 是例子。该结构适合翻译等条件序列任务，但与把源和目标拼成一个因果序列的内存计算路径不同。

| 架构 | 注意力方式 | 典型输出 |
| --- | --- | --- |
| Encoder-only | 双向自注意力 | 上下文状态、任务头 |
| Decoder-only | 因果自注意力 | 下一 token logits |
| Encoder-Decoder | 编码自注意力、解码因果注意力、交叉注意力 | 目标 token logits |

以翻译为例，源序列 5 个 token、目标输入 3 个 token，每个头的 Encoder 自注意力分数为 $`5\times5`$，Decoder 自注意力为 $`3\times3`$，Cross-Attention 为 $`3\times5`$。Decoder-only 方案可用分隔符拼接源和目标，目标位置能读来源及较早目标，而源状态不能读未来。这是结构差异，不是普适的质量排名。

## Part 2 — 阅读现代 Decoder 配置

假设一个教学用 Llama 风格模型（不是具体公开检查点）：词表 32,000，宽度 4096，32 层，32 个 Q Head，8 个 KV Head，头宽 128，门控 FFN 中间宽度 11008。假设每层两组 RMSNorm 缩放，末尾一组归一化，无偏置，全头宽 RoPE。

```mermaid
flowchart TD
  I["Token IDs: B,T"] --> E["Embedding: B,T,d"]
  E --> D["Repeat L pre-norm decoder blocks"]
  D --> N["Final RMSNorm"]
  N --> H["LM head: B,T,V"]
  H --> S["Select next token"]
```

每个 Block 遵循第 07 课；RoPE 作用于投影后的 Q/K（第 08 课）。Q 投影输出宽度 d，K/V 则为 KV 头数乘头宽。Llama、Qwen 等模型家族有不同词表、层数、头数、专家配置和权重共享方式，应读实际 config 与源码而非假设每个版本相同。

设 V 为词表，d 为模型宽度，m 为 FFN 宽度，L 为层数，$`H_{kv}`$ 为 KV 头数，$`d_h`$ 为头宽：

```math
\begin{aligned}
N_{\mathrm{emb}}&=Vd=131{,}072{,}000,\\
N_{\mathrm{attn}}&=2d^2+2dH_{kv}d_h=41{,}943{,}040,\\
N_{\mathrm{ffn}}&=3dm=135{,}266{,}304,\\
N_{\mathrm{block}}&=N_{\mathrm{attn}}+N_{\mathrm{ffn}}+2d\\
&=177{,}217{,}536.
\end{aligned}
```

每层两组 RMSNorm 缩放向量共 8192 个参数。该 RoPE 采用固定频率，不是可训练位置表。若输出层共享输入权重，总参数量为：

```math
N_{\mathrm{tied}}=Vd+LN_{\mathrm{block}}+d=5{,}802{,}037{,}248.
```

不共享则增加 $`Vd`$，总量 5,933,109,248。每参数两字节，共享模型权重载荷约 10.81 GiB，不计缓存、激活及分配器开销。不要把词表大小误作模型宽度，也不能重复计算共享存储。

## Part 3 — 稠密模型与混合专家（Mixture of Experts）

稠密 FFN 对各 token 应用相同参数函数。MoE 层有 E 个专家网络及一个路由器（router），对每个 token 计算专家分数。简化 Top-k 变体中，路由器将隐藏行 x 线性映射到 E 个 logits：

```math
r=xW_r,\qquad W_r\in\mathbb{R}^{d\times E}.
```

选择前 k 个专家构成集合 S，再对选中分数归一化（常见约定之一）：

```math
w_i=\frac{e^{r_i}}{\sum_{j\in S}e^{r_j}},\quad
y=\sum_{i\in S}w_iF_i(x).
```

例：路由 logits [2,1,0,-1]，k=2，选择专家 0、1，归一化权重约 .731059 和 .268941。专家输出假设为 [2,0] 与 [0,4]：

```math
y\approx0.731059[2,0]+0.268941[0,4]=[1.462118,1.075766].
```

若八个专家各一亿参数，共享部分两亿，简化总参数为十亿。每 token 选择两个专家时，名义活跃参数（active parameters）为四亿（此处忽略路由器参数）。硬件仍需存储或访问全部专家。一个 batch 即使每 token 只用两个专家，也可能激活所有专家。

大量 token 选同一专家会造成负载不均（load imbalance）。某些训练方法采用辅助负载均衡损失，容量与分发策略因架构而异。专家并行（expert parallelism）将专家分布到多个设备，可能需要 All-to-All 通信并增加尾延迟。MoE 并不保证比任何 Dense 模型更便宜或更快，需要比较内存、吞吐、质量和路由行为。

## Part 4 — 量化、推理模型及多模态

量化（Quantization）用低精度表示数值。简单的对称整数量化选择正尺度 s，将 x/s 四舍五入、裁剪到整数范围，再近似恢复 x：

```math
q=\operatorname{clip}(\operatorname{round}(x/s),q_{\min},q_{\max}),\qquad \hat x=sq.
```

若 s=0.1、x=0.34，则 q=3、恢复值 0.3，误差 -0.04。真实权重量化通常使用分组、尺度，有时使用零点，并由内核反量化或直接运算。60 亿参数 FP16 权重载荷为 12 GB，理想打包四位权重为 3 GB，不计尺度、元数据及未量化层。低精度不一定更快，取决于硬件与带宽。KV Cache 精度是另一项独立选择。

推理型模型（reasoning-oriented model）可能经过训练生成更长的中间计算，或使用更多推理 token。测试时计算（test-time compute）还包括多次采样、验证或搜索。额外计算可能提高某些任务的效果，也会增加延迟和成本，仍可能失败。Reasoning Budget 是接口支持时的一种服务控制，不是正确性保证。推理长度不等于事实准确率。

视觉语言模型（Vision-Language Model，VLM）通常编码图像 patch 或其他视觉特征，将其投影到兼容表示，再经共享注意力或交叉注意力与文字融合。假设 224×224 图像采用不重叠的 16×16 patch，则有 $`14\times14=196`$ 个 patch，不计额外 token 或压缩。实际视觉 token 数取决于架构和预处理。文档截图、图表与 OCR 任务可能受益于视觉能力，但纯文字提取可能更便宜、更易验证。应评估视觉质量、模态成本与隐私约束。

## Part 5 — 模型选择是一个实验

假设便宜模型每次成本 1 单位，20% 请求再升级到额外成本 5 的模型。每个进入系统请求的期望成本：

```math
\mathbb{E}[C]=1+0.2(5)=2.
```

这并非质量指标。如果 100 个请求耗费 200 单位，90 个成功，每成功一次成本为 $`200/90\approx2.22`$。应计入失败尝试、重试和路由开销。对相同留出任务比较便宜模型、强模型和路由方案，固定工具、数据、输出契约及预算定义，并记录模板、版本、生成配置和 reasoning budget。

尽量使用可外部验证的标准：准确字段、Schema 合法性、证据支持、可执行测试或人工标注。按任务类型报告成功率、p50/p95 延迟、超时与成本。配对比较与不确定性估计比单一排行榜更有意义。不要只凭回答流畅度或不相关公开基准选择模型。

## 综合实践（Integrated Practice）

阅读 fundamentals.py 的 TinyLM，追踪 Embedding、Blocks、Final Norm、共享 LM Head。使用实际配置推导唯一可训练参数量，与 sum(p.numel() for p in model.parameters()) 比较。随后阅读前几课固定版本的 Llama 源码和 Mixtral 论文中的路由与专家分发，解释教学预算哪些适用、哪些不适用。设计包含提取、推理、检索的 30 个任务的模型选择实验，未运行前不得声称结果。

## 工程实践

根据留出任务成功率、p95 延迟、上下文表现、结构化输出可靠性和每成功请求成本选择检查点。推理型检查点（reasoning-oriented checkpoint）可能多耗推理 token；使用可外部验证的答案比较不同推理预算，并记录截断。量化（quantization）以可能的质量损失和硬件兼容性限制换取存储或带宽节省；权重及 KV 可分别选精度。追踪 TinyLM 的稠密路径，再与 Mixtral 的路由和专家分发比较。

阅读共享实现中的 `TinyLM`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## 课程总结（Summary）

Encoder、Decoder、Encoder-Decoder 的可见范围及输出路径不同。现代 Decoder 配置提供估算权重和注意力状态所需参数。MoE 将总参数与名义活跃参数区分。量化、推理计算、多模态都会引入质量与成本权衡。选择模型需要代表性实测，而不是架构标签。

## 知识检查（Knowledge Checks）

1. 源长度 7、目标长度 4，推导三个注意力分数矩阵形状。
2. 将例子中的 KV Head 减为 4，输出改成不共享，重新计算参数。
3. 为什么 MoE 总权重存储不等于每 token 活跃参数？
4. 若便宜模型在特定任务类别失败，如何比较路由策略？
5. 为什么某些硬件上 4-bit 模型可能比 FP16 慢？

## 面试题

1. 在较小的稠密模型与较大的推理模型或 MoE 模型之间如何选？什么会使比较失效？

[参考答案](Interview-Answers.CN.md#lesson-09)

## 一手参考资料

- [Llama 3 report](https://arxiv.org/abs/2407.21783)
- [T5](https://arxiv.org/abs/1910.10683)
- [Mixtral](https://arxiv.org/abs/2401.04088)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [QLoRA](https://arxiv.org/abs/2305.14314)
