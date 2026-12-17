# Lecture 01 — Introduction to LLM

大语言模型与系统工程导论 · CMU 11-868 Large Language Model Systems · Fall 2026

**Official date:** August 24, 2026

[Course index](../README.md) · [Week 01](Week-01.md) · [Official slides](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-01-intro.pdf) · [Official syllabus](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent Study Notes（独立学习笔记）。依据官方课件主题及顺序整理，不是 CMU 官方讲稿。Foundation Supplement 和 Industry Extension 为额外基础及工程补充。示例数值为理论计算或假设数据，不代表实测。

## 0. Overview

为什么已经知道 Transformer 如何工作，还需要学习 LLM Systems？模型开发关注预测能力、训练目标和质量，AI Infrastructure Engineering 则关注计算、内存、数据移动、并行、调度与成本。训练出了 70B 模型，并不意味着可以将其放在任意 GPU 上，也不意味着能同时低延迟服务大量用户。

```mermaid
flowchart TD
    A[AI Applications] --> B[LLM Architecture]
    B --> C[Training and Inference Systems]
    C --> D[Deep Learning Frameworks]
    D --> E[Runtime and Kernels]
    E --> F[GPU, CPU, Memory, Interconnect]
```

### Learning Objectives

- 理解语言模型数学与硬件执行之间的关系。
- 估算模型参数量、权重容量、训练状态和计算量。
- 理解 CPU、GPU、Memory Hierarchy、Data Movement。
- 掌握 FLOPs、FLOP/s、Latency、Throughput、Arithmetic Intensity。
- 使用 Roofline Model、Amdahl's Law 分析系统瓶颈。
- 通过 Benchmark 比较 CPU/GPU 矩阵乘法性能。

### Prerequisites

基本 Linear Algebra、Probability、Python、Transformer 和 Backpropagation。计算机体系结构基础按需从零补充；本讲不要求掌握 CUDA。

### Course Outline

| Part | 官方对应主题 | 学习重点 |
| --- | --- | --- |
| I | LLM capabilities and scaling | 模型演进、参数及资源 |
| II | Language modeling foundations | 概率、架构、训练、评估 |
| III | LLM systems challenges | 算子、抽象、扩展、数据移动 |
| IV | 自学补充 | Benchmark、性能分析与面试训练 |

---

## Part I — Capabilities of LLMs

## 1. Evolution and Model Scale

### 1.1 From task-specific models to LLMs

传统 NLP 通常为翻译、情感分析、问答等不同任务分别开发模型。现代 LLM 利用共享参数处理多种任务。模型规模增大后，训练资源需求上升；统一推理服务中的输入、输出长度和计算需求不同，因此系统还必须管理异构工作负载。

代表性历史模型（用于理解数量级，不是排行榜）：

| Model | Year | Approximate parameters |
| --- | ---: | ---: |
| Transformer Base | 2017 | 65M |
| GPT-1 | 2018 | 117M |
| GPT-2 (largest) | 2019 | 1.5B |
| GPT-3 (largest) | 2020 | 175B |
| PaLM (largest) | 2022 | 540B |
| Llama 3.1 (405B) | 2024 | 405B |

K、M、B、T 分别对应 $10^3,10^6,10^9,10^{12}$。7B 指约 70 亿参数，而非 7GB 文件或 70 亿 Token。

### 1.2 What is a parameter?

Linear Layer：

$$
Y=XW+b
$$

例如：

$$
X=\begin{bmatrix}1&2&3\end{bmatrix},\quad
W=\begin{bmatrix}0.1&0.4\\0.2&0.5\\0.3&0.6\end{bmatrix},\quad
b=\begin{bmatrix}0.1&0.2\end{bmatrix}.
$$

则

$$
Y=\begin{bmatrix}1.5&3.4\end{bmatrix}.
$$

| Symbol | Shape | Meaning |
| --- | --- | --- |
| $X$ | $1\times3$ | 输入特征 |
| $W$ | $3\times2$ | 权重 |
| $b$ | $1\times2$ | 偏置 |
| $Y$ | $1\times2$ | 输出 |

本层有 $3\times2+2=8$ 个 Trainable Parameters。Transformer 中 Embedding、Attention Projection、MLP 都包含大量参数，同一层通常为各个 Token 共享权重。

### 1.3 Data Types and Weight Memory — Foundation Supplement

| Data Type | Bits | Bytes/value |
| --- | ---: | ---: |
| FP64 | 64 | 8 |
| FP32 | 32 | 4 |
| FP16 | 16 | 2 |
| BF16 | 16 | 2 |
| INT8 | 8 | 1 |
| INT4 | 4 | 0.5（理想紧凑存储） |

BF16 的指数范围较大，FP16 的有效尾数位较多。量化还可能需要 Scale、Zero Point 等元数据。

$$
M_{\rm weights}=N_{\rm params}s
$$

$N_{\rm params}$ 为参数数量，$s$ 为 Bytes/parameter，$M_{\rm weights}$ 为 Bytes。本笔记使用十进制 GB（$10^9$ Bytes），区别于 GiB（$2^{30}$ Bytes）。

7B BF16：

$$
7\times10^9\times2=14\times10^9\ {\rm Bytes}=14\ {\rm GB}.
$$

70B BF16：

$$
70\times10^9\times2=140\ {\rm GB}.
$$

| Model | FP32 | BF16 / FP16 | INT8 | INT4 (ideal) |
| --- | ---: | ---: | ---: | ---: |
| 7B | 28 GB | 14 GB | 7 GB | 3.5 GB |
| 32B | 128 GB | 64 GB | 32 GB | 16 GB |
| 70B | 280 GB | 140 GB | 70 GB | 35 GB |

仅权重容量的最少 GPU 数量下界（假设能够有效切分）：

$$
G_{\min}=\left\lceil\frac{M_{\rm weights}}{M_{\rm gpu}}\right\rceil.
$$

70B BF16 的权重理论上至少需要两张 80GB GPU。实际还要考虑 Activations、KV Cache、临时 Buffer 及切分限制。

### 1.4 Capabilities and system implications

- Instruction Following（指令遵循）：不同请求可能具有不同输入/输出长度与资源需求。
- In-context Learning（上下文学习）：通过上下文示例学习任务，不更新权重；增加上下文可能增加计算和 KV Cache。
- Agentic Capability（工程补充）：模型借助工具和外部结果完成任务，一次用户请求可能触发多轮 Inference。

```mermaid
flowchart LR
    U[User request] --> L[LLM inference]
    L --> T[Tool execution]
    T --> R[Tool result]
    R --> L
    L --> O[Final response]
```

---

## Part II — Mathematical Foundations

## 2. Autoregressive Language Modeling

### 2.1 Next-token probability

输入 The capital of France is，模型计算整个词表中下一个 Token 的条件概率，再根据 Greedy Decoding 或 Sampling 等策略选择 Token。

$$
P_\theta(x_t\mid x_{<t})
$$

$\theta$ 为模型参数，$x_t$ 为位置 $t$ 的目标 Token，$x_{<t}$ 为已知上下文。概率无量纲，范围 0 至 1。

### 2.2 Probability Chain Rule

条件概率定义 $P(A,B)=P(A)P(B\mid A)$。扩展到长度为 $T$ 的序列：

$$
P_\theta(x_{1:T})=\prod_{t=1}^{T}P_\theta(x_t\mid x_{<t}).
$$

标准 Autoregressive Decoding 中，Token 之间存在 Sequential Dependency：

```text
I love             -> AI
I love AI          -> because
I love AI because  -> it
```

生成 100 个 Token 通常需要 100 次依次推进的预测（首次预测可来自 Prefill）。训练时已知真实序列，可以利用 Causal Mask 并行计算多个位置；推理时尚未选择的 Token 无法独立同时生成。Speculative Decoding 将在后续课程学习。

### 2.3 Tensor shapes

假设 $B=2$（Batch Size），$T=4$（Sequence Length），$d=768$（Hidden Dimension），$V=32000$（Vocabulary Size），$L=12$（Transformer Layers）。

```mermaid
flowchart TD
    A["Token IDs [2, 4]"] --> B["Embedding [2, 4, 768]"]
    B --> C["12 Transformer blocks [2, 4, 768]"]
    C --> D["Output projection [2, 4, 32000]"]
    D --> E["Softmax / Token selection"]
```

Output Projection：

$$
Z=HW_{\rm out}+b
$$

$$
H\in\mathbb R^{B\times T\times d},\quad W_{\rm out}\in\mathbb R^{d\times V},\quad b\in\mathbb R^V.
$$

$$
Z\in\mathbb R^{B\times T\times V}.
$$

$Z$ 是未经归一化的 Logits。Softmax 按词表维度归一化：

$$
p_i=\frac{e^{z_i}}{\sum_{j=1}^{V}e^{z_j}}.
$$

$i,j$ 是词表索引，$z_i$ 是标量 Logit，$p_i$ 是概率；分母使所有概率之和为 1。Output Projection 的权重数：

$$
dV=768\times32000=24{,}576{,}000.
$$

若使用 Weight Tying（输入输出权重共享），需避免重复计算总参数量。训练通常计算多个位置的 Logits，生成时往往仅需要当前预测位置。

## 3. Three model architectures

| Architecture | Typical attention | Example | Usage |
| --- | --- | --- | --- |
| Encoder-only | 双向 | BERT | 文本理解 |
| Encoder-decoder | Encoder 双向，Decoder 因果与 Cross-Attention | T5 | 条件生成、序列转换 |
| Decoder-only | 因果 | GPT | 自回归生成 |

三种架构的计算依赖、并行机会和缓存策略不同。Decoder-only 推理通常利用 KV Cache 避免重复计算历史位置的 Key、Value。

## 4. Training Pipeline

```mermaid
flowchart LR
    A[Raw text] --> B[Pre-training]
    B --> C[Base model]
    C --> D[Supervised fine-tuning]
    D --> E[Instruction-tuned model]
    E --> F[Preference / reward optimization]
    F --> G[Aligned model]
```

Pre-training 学习语言与模式；SFT 通过 Instruction-Response 等样本适配任务；Reinforcement Learning / Preference Optimization 利用奖励或偏好信号优化行为，并非所有模型都采用相同过程。

### 4.1 Training vs. Inference

| Training | Inference |
| --- | --- |
| Forward Pass | Forward Pass |
| Loss Calculation | Token selection |
| Backward Pass | 通常不需要反向传播 |
| Optimizer Update | 通常不更新参数 |
| Activations, Gradients, Optimizer States | Weights, KV Cache, Buffers |

### 4.2 Training Memory — Foundation Supplement

示例使用 BF16 权重与梯度、FP32 Master Weights 和 FP32 Adam Moments：

| State | Bytes/parameter | 7B model |
| --- | ---: | ---: |
| BF16 Weights | 2 | 14 GB |
| BF16 Gradients | 2 | 14 GB |
| FP32 Master Weights | 4 | 28 GB |
| Adam First Moment | 4 | 28 GB |
| Adam Second Moment | 4 | 28 GB |
| Total | 16 | 112 GB |

这是具体 Mixed Precision Adam 配置示例，实际精度、分片、优化器实现可能不同。

$$
M_{\rm train}=M_{\rm weights}+M_{\rm gradients}+M_{\rm optimizer}+M_{\rm activations}+M_{\rm other}.
$$

各项单位均为 Bytes。在此 Optimizer Memory 包含 Master Weights。反向传播需要保存或重新计算 Activations；其大小取决于 Batch Size、Sequence Length、模型结构及 Checkpointing。7B 模型仅权重需要 14GB，而上述训练配置仅参数相关状态便需要 112GB。

## 5. Training Objective and Evaluation

### 5.1 Cross-Entropy / Negative Log-Likelihood

最大化序列似然：

$$
\max_\theta\prod_{t=1}^{T}P_\theta(x_t\mid x_{<t}).
$$

自然对数单调递增，可以把概率乘积转换成求和，减少数值下溢的风险；加负号转为最小化，除以有效目标 Token 数：

$$
\mathcal L(\theta)=-\frac{1}{T}\sum_{t=1}^{T}\ln P_\theta(x_t\mid x_{<t}).
$$

交叉熵的一般形式为 $-\sum_i q_i\ln p_i$；One-hot 标签仅保留真实类别 $-\ln p_y$。$T$ 表示参与计算的目标数量（需排除 Masked Positions），损失为标量，使用自然对数时可解释为 nats/token。

三个目标概率 0.8、0.5、0.2：

$$
\mathcal L=-\frac{\ln0.8+\ln0.5+\ln0.2}{3}\approx0.8419.
$$

### 5.2 Perplexity

$$
{\rm PPL}=e^{\mathcal L}\approx2.32.
$$

PPL 无量纲，表示真实 Token 概率的几何平均逆概率，而非实际候选词数量。比较困惑度需采用一致的 Tokenizer、语料与损失计算口径。

### 5.3 Model vs. System Performance

| Model performance | System performance |
| --- | --- |
| Accuracy, F1 | Latency |
| Perplexity | Throughput |
| Pass@k | Memory Usage |
| ROUGE, Task Success | GPU Utilization, Cost per Token |

优化系统通常希望保持质量，降低成本与延迟。Quantization 等方法可能改变模型质量，必须同时评估质量与系统效率。


---

## Part III — Challenges in LLM Systems

## 6. Computer Architecture Basics — Foundation Supplement

CPU（Central Processing Unit）擅长通用计算、复杂控制逻辑和低延迟任务。GPU（Graphics Processing Unit）投入大量硬件资源进行大规模并行计算及高吞吐量处理。CPU Core 与 GPU Execution Unit 不能简单按数量直接比较。

例如 $c_i=a_i+b_i$，不同的输出元素彼此独立，可以采用 Data Parallelism。Transformer 中大量 Matrix Multiplication 也具有这种特征。

### 6.1 Memory Hierarchy

| Memory | Main role |
| --- | --- |
| Registers | 计算单元立即使用的数据 |
| L1 / L2 Cache | 硬件管理的高速缓存 |
| Shared Memory | GPU Block 内显式管理的共享存储 |
| VRAM / Device Memory | 模型权重、Tensor、KV Cache |
| Host RAM | CPU 运行中的程序和数据 |
| SSD | 长期存储模型文件和数据集 |

典型独立 GPU 计算机的简化数据加载流程：

```text
SSD checkpoint
    ↓
Host RAM
    ↓ PCIe / other interconnect
GPU memory (VRAM)
    ↓ L2 / L1 / shared memory / registers as appropriate
GPU compute units
```

数据从一个层次移动到另一个层次需要时间。很多 LLM Systems 优化本质是在减少 Data Movement，而不是只减少运算数量。Apple Silicon 使用 Unified Memory Architecture，CPU 和 GPU 可共享物理内存，和传统独立 GPU 的组织方式不同，但带宽、数据局部性和缓存仍然重要。

## 7. Fundamental Computational Operators

| Layer | Typical operators |
| --- | --- |
| Linear | MatMul, Addition |
| Attention | MatMul, Softmax, Memory Movement |
| LayerNorm | Reduction, Element-wise |
| GELU | Element-wise |
| Softmax | Max / Sum reduction, Exponential, Division |

### 7.1 Matrix Multiplication

$$
A\in\mathbb R^{M\times K},\quad B\in\mathbb R^{K\times N},\quad C=AB\in\mathbb R^{M\times N}.
$$

每个输出元素：

$$
C_{ij}=\sum_{k=1}^{K}A_{ik}B_{kj}.
$$

$M$ 是 A 的行数，$K$ 是内部维度，$N$ 是 B 的列数，$i,j$ 是输出索引，$k$ 是累加索引。输出矩阵共有 $MN$ 个元素。

例如：

$$
\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}
\begin{bmatrix}7&8\\9&10\\11&12\end{bmatrix}
=
\begin{bmatrix}58&64\\139&154\end{bmatrix}.
$$

左上角为 $1\times7+2\times9+3\times11=58$。不同输出元素可以独立计算，因此可以并行；单个元素的求和也可以通过并行归约实现。

### 7.2 FLOPs vs. FLOP/s

| Term | Meaning |
| --- | --- |
| FLOP | 一次浮点运算 |
| FLOPs | 浮点运算总数、工作量 |
| FLOP/s or FLOPS | 每秒浮点运算速度 |
| GFLOP/s | $10^9$ FLOP/s |
| TFLOP/s | $10^{12}$ FLOP/s |
| PFLOP/s | $10^{15}$ FLOP/s |

论文有时混用大小写，注意结合单位。每个输出元素包括 $K$ 次乘法与 $K-1$ 次加法，所以传统算法：

$$
F=MN(2K-1).
$$

工程上通常采用：

$$
F\approx2MNK.
$$

一次 FMA（Fused Multiply-Add）通常计作 2 FLOPs。两个 $4096\times4096$ 矩阵的计算量：

$$
F\approx2\times4096^3=137{,}438{,}953{,}472\ {\rm FLOPs}\approx137.44\ {\rm GFLOPs}.
$$

若 GPU 峰值 $P_{\rm peak}=100$ TFLOP/s，理想计算时间下界：

$$
t_{\rm compute}\ge\frac{F}{P_{\rm peak}}=
\frac{137.44\times10^9}{100\times10^{12}}
\approx1.3744\ {\rm ms}.
$$

$F$ 为 FLOPs，$P$ 为 FLOP/s，$t$ 为 Seconds。实际还受数据类型、内存带宽、Kernel 实现和硬件利用率影响。

### 7.3 Element-wise and Reduction

Element-wise Operation（逐元素运算）示例 ReLU：

$$
y_i=\max(0,x_i).
$$

输入 $[1,-2,3,-4]$，输出 $[1,0,3,0]$，各位置彼此独立。

Reduction（归约）：

$$
s=\sum_{i=1}^{N}x_i.
$$

先计算局部和再合并为总和，类似 Parallel Reduction Tree。GPU 归约需要考虑线程协作、同步和共享内存。

## 8. System Abstraction and Software Stack

从 Python 到 GPU 的典型矩阵乘法路径：

```mermaid
flowchart TD
    A["Python: torch.matmul(a,b)"] --> B[PyTorch Dispatcher / ATen]
    B --> C[Backend library or kernel]
    C --> D[CUDA runtime and driver]
    D --> E[GPU hardware]
```

PyTorch 提供高层 API、Tensor、AutoDiff 和算子分派；底层可能调用 cuBLAS/cuBLASLt 等优化库，不是 Python 逐元素计算。实际路径取决于 Device、Shape、Data Type 及软件版本。

课程关注三个层次：

1. Low-level Operators / Kernels：单设备计算及数据访问。
2. Deep Learning Frameworks：Tensor、Computation Graph、AutoDiff。
3. Distributed / Parallel Systems：设备之间的计算划分、调度与通信。

## 9. Computation vs. Data Transfer

### 9.1 Bandwidth

$$
t_{\rm memory}\ge\frac{D}{BW}.
$$

$D$ 为 Bytes，$BW$ 为 Bytes/s，$t$ 为 Seconds。

若读取 10 GB，带宽 1000 GB/s：

$$
t_{\rm memory}\ge\frac{10}{1000}=0.01\ {\rm s}=10\ {\rm ms}.
$$

即便计算只需要 1ms，数据传输仍可能成为主要瓶颈。

### 9.2 Types of bottlenecks

| Bottleneck | Limiting factor | Potential optimization |
| --- | --- | --- |
| Compute-bound | 浮点计算能力 | Tensor Core, efficient arithmetic |
| Memory-bound | 内存带宽或访问延迟 | Data reuse, Kernel Fusion |
| Communication-bound | 设备间通信 | Parallel strategy, communication overlap |
| Launch-bound | 启动调度开销 | Kernel Fusion, CUDA Graph |

必须结合 Profiling 判断，不能只根据 GPU 型号推断。

### 9.3 Arithmetic Intensity and Roofline — Foundation Supplement

$$
I=\frac{F}{D}\quad[{\rm FLOPs/Byte}].
$$

$F$ 是计算量，$D$ 是经过指定内存层次的数据量（例如 HBM）。算术强度越高，每读取一个 Byte 的数据能进行的算术运算越多。

Roofline Model：

$$
P_{\rm attainable}\le\min(P_{\rm peak}, BW\cdot I).
$$

$P_{\rm peak}$ 单位是 FLOP/s，$BW$ 单位是 Bytes/s，$I$ 是 FLOPs/Byte。两种限制的交点（Ridge Point）为：

$$
I_{\rm ridge}=\frac{P_{\rm peak}}{BW}.
$$

示例：峰值 100 TFLOP/s，带宽 1 TB/s，转折点为 100 FLOPs/Byte。

| Arithmetic intensity | Bandwidth roof | Overall upper bound | Limiting regime |
| ---: | ---: | ---: | --- |
| 20 FLOPs/Byte | 20 TFLOP/s | 20 TFLOP/s | Memory-bound |
| 50 FLOPs/Byte | 50 TFLOP/s | 50 TFLOP/s | Memory-bound |
| 100 FLOPs/Byte | 100 TFLOP/s | 100 TFLOP/s | Ridge |
| 200 FLOPs/Byte | 200 TFLOP/s | 100 TFLOP/s | Compute-bound |

若只将峰值计算能力提高至 200 TFLOP/s，在 $I=20$ 且带宽不变时，上限仍为 20 TFLOP/s。Roofline 是理想上限，实际还会受访存延迟、调度和指令效率限制。

## 10. Why LLM Inference Is Often Memory-bound — Industry Extension

假设一个 Dense 7B BF16 模型，Batch Size = 1，单次 Decode Step 需要从 GPU 显存读取约 14 GB 权重来生成一个 Token。有效带宽假设为 2 TB/s，即 2000 GB/s。

$$
t_{\rm read}\ge\frac{14\ {\rm GB}}{2000\ {\rm GB/s}}=0.007\ {\rm s}=7\ {\rm ms}.
$$

仅考虑权重读取所得到的生成速率上界：

$$
R\le\frac{1\ {\rm token}}{0.007\ {\rm s}}\approx142.9\ {\rm tokens/s}.
$$

**分子 1 代表单次解码生成的一个 Token**，不是参数量、Batch Size 或一个秒。更通用的 Throughput 为 Token 数量除以执行时间。

上述上限依赖每步读取权重的简化假设，尚未计入 KV Cache、Attention、Kernel Launch 等开销。Prefill 与 Decode 的计算模式不同，不能认定所有 LLM Inference 都是 Memory-bound。

### 10.1 Batching

多个请求组成 Batch 后，有机会共享一次权重读取，从而提高 Arithmetic Intensity 和 Aggregate Throughput。Batch Size 增大也会增加 Activation、KV Cache 和排队延迟，不一定越大越好。

### 10.2 Latency and Throughput

| Metric | Meaning | Units |
| --- | --- | --- |
| Latency | 请求完成时间 | ms, s |
| Throughput | 单位时间完成的工作量 | req/s, tokens/s |
| TTFT | Time to First Token | ms, s |
| TPOT | Time per Output Token | ms/token |

假设两个 Server（非实测）：

| Server | Mean request latency | Aggregate throughput |
| --- | ---: | ---: |
| A | 0.5 s | 20 req/s |
| B | 2 s | 100 req/s |

负载可比时，实时 Chatbot 通常更关注延迟、TTFT、TPOT 和 Tail Latency；Offline Batch Processing 更关注总体吞吐量和成本。不存在脱离工作负载的绝对最佳系统。

## 11. Scaling LLM Systems

多 GPU 可以增加算力或容量，但需要考虑数据划分、设备通信、同步、负载不均和调度成本。

```mermaid
flowchart TD
    A[Training batch] --> B[GPU 0 local gradient]
    A --> C[GPU 1 local gradient]
    A --> D[GPU 2 local gradient]
    B --> E[Gradient synchronization]
    C --> E
    D --> E
    E --> F[Parameter update]
```

### 11.1 Amdahl's Law — Foundation Supplement

假设固定工作量中比例 $p$ 可理想并行化，$1-p$ 为串行部分，$n$ 为设备数量：

$$
S(n)=\frac{1}{(1-p)+p/n}.
$$

$S$ 为加速倍数；并行效率 $E(n)=S(n)/n$。假设训练需要 100 小时，95% 可并行化：

$$
S(8)=\frac{1}{0.05+0.95/8}\approx5.93.
$$

$$
T_8=100(0.05+0.95/8)=16.875\ {\rm hours}.
$$

8 张 GPU 并非一定只需要 12.5 小时。这里还未计入通信、负载不均及调度成本。对于 $p=0.95$，无限设备的理论加速上限为 20 倍。

## 12. Model–Algorithm–System Co-design

算法、模型和硬件必须共同考虑。

| Technique | System idea |
| --- | --- |
| FlashAttention | 重新安排 Attention 的计算与内存访问 |
| PagedAttention | 改善 KV Cache 管理 |
| Quantization | 减少数值存储和数据搬运，需要硬件与软件支持 |
| Distributed training | 分散计算和状态，协调通信 |

这些是后续专题的动机，不替代对应章节的详细学习。


---

## Part IV — Implementation & Hands-on Practice

## 13. CPU vs GPU Matrix Multiplication Benchmark

独立学习实验，非 CMU HW1。建议使用 NVIDIA GPU 的 Colab Runtime；Apple Silicon Mac 可以尝试 MPS Backend。本实验默认 FP32，测量端到端算子平均延迟，不单独测量 Host-to-Device Copy 或纯 GPU Kernel 时间。

```python
import time
import torch

def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()

@torch.no_grad()
def benchmark_matmul(n, device, iterations=10):
    a = torch.randn(n, n, device=device, dtype=torch.float32)
    b = torch.randn(n, n, device=device, dtype=torch.float32)

    # Warm-up
    for _ in range(3):
        c = a @ b
    synchronize(device)

    # Measure average execution time
    start = time.perf_counter()
    for _ in range(iterations):
        c = a @ b
    synchronize(device)
    end = time.perf_counter()

    avg_time = (end - start) / iterations
    flops = 2 * n ** 3
    gflops_per_sec = flops / avg_time / 1e9
    return avg_time * 1000, gflops_per_sec

devices = ["cpu"]
if torch.cuda.is_available():
    devices.append("cuda")
elif torch.backends.mps.is_available():
    devices.append("mps")

for n in [128, 512, 1024, 2048, 4096]:
    for device in devices:
        latency, performance = benchmark_matmul(n, device)
        print(
            f"Size: {n:4d} | "
            f"Device: {device:4s} | "
            f"Latency: {latency:9.3f} ms | "
            f"Performance: {performance:10.2f} GFLOP/s"
        )
```

### 13.1 Code analysis

- 创建随机 Tensor 时指定 Device 与 Data Type；输入分配不包含在正式计时内。
- Warm-up 减少初始化和库加载等因素对测量的影响。
- CUDA 操作经常异步提交，计时前后同步才能等待实际任务执行完成。
- 方阵乘法的近似 FLOPs 为 $2n^3$。
- 实际计算吞吐量为 FLOPs 除以平均时间，再换算为 GFLOP/s。
- 代码中仍包含 Python 调用、结果分配等开销，不是纯 Kernel Benchmark。

严谨的 Benchmark 还需要检查正确性，记录 CPU/GPU 型号、线程数、精度设置（例如 TF32 是否启用）、软件版本，并重复测量。代码尚未在学习者硬件上实际执行。

### 13.2 Record measurements

| Matrix size | CPU latency (ms) | GPU latency (ms) | GPU speedup |
| --- | ---: | ---: | ---: |
| 128 × 128 | — | — | — |
| 512 × 512 | — | — | — |
| 1024 × 1024 | — | — | — |
| 2048 × 2048 | — | — | — |
| 4096 × 4096 | — | — | — |

$$
S=\frac{t_{\rm CPU}}{t_{\rm GPU}}.
$$

### 13.3 Why small matrices may not benefit much from GPU

课堂讨论：大矩阵本身包含大量可并行计算，因此符合 GPU 的设计优势。需要修正的是，小矩阵不是因为输出之间有更多数据依赖，而是因为并行工作量少和固定开销占比高。

| Example | Small (4 × 4) | Large (4096 × 4096) |
| --- | ---: | ---: |
| Output elements | 16 | 16,777,216 |
| Approximate FLOPs | 128 | 137,438,953,472 |

无论矩阵大小，各输出元素均可独立计算。较小的矩阵可能无法充分占用 GPU 计算资源，而且 Kernel Launch Overhead 相对显著。大矩阵更有机会提供足够多的并行任务、实现数据复用、摊薄固定开销（Amortization）。

假设示例（非实测）：

| Time component | Small matrix | Large matrix |
| --- | ---: | ---: |
| Kernel Launch | 10 μs | 10 μs |
| Computation | 1 μs | 990 μs |
| Total | 11 μs | 1000 μs |
| Launch overhead share | 90.9% | 1% |

关键词：Parallelism、Hardware Utilization、Amortization of Overhead。矩阵增大并不保证加速比永远单调上升；实际表现还取决于硬件、算法、内存访问和精度。

---

## Part V — Final Summary

```mermaid
flowchart TD
    A[LLM Scaling] --> B[Computation]
    A --> C[Memory]
    A --> D[Communication]
    B --> E[System Optimization]
    C --> E
    D --> E
    E --> F[Lower latency / higher throughput / lower cost]
```

| Formula | Engineering use |
| --- | --- |
| $M=N_{\rm params}s$ | 权重容量 |
| $F\approx2MNK$ | 矩阵乘法计数 |
| $t_{\rm compute}\ge F/P_{\rm peak}$ | 理论计算时间下界 |
| $t_{\rm memory}\ge D/BW$ | 理论传输时间下界 |
| $I=F/D$ | 算术强度 |
| $P_{\rm attainable}\le\min(P_{\rm peak},BW I)$ | Roofline 上界 |
| $S(n)=1/(1-p+p/n)$ | 理想并行加速比 |
| $\mathrm{PPL}=\exp(\mathcal L)$ | 困惑度 |

系统工程思维：看到一个 Transformer 时，不仅看到模型架构、概率预测和网络层，还应该看到矩阵算子、内存分配、数据移动、计算依赖与硬件资源。

## 14. Knowledge Assessment

自学验收题（非 CMU 官方 Quiz），每题 10 分，不提前提供答案。

1. 一个 32B LLM 使用 BF16 与 INT8 时，权重分别需要多少 GB？
2. 为什么 Training 通常比 Inference 消耗更多显存？
3. 矩阵 A 的 Shape 为 [128, 4096]，B 的 Shape 为 [4096, 4096]，输出 Shape 和近似 FLOPs 是多少？
4. 200 TFLOP/s 的理论峰值下，执行 400 GFLOPs 至少需要多少时间？
5. 2 TB/s 带宽下，读取 40 GB 数据的理论时间下界是多少？
6. 峰值 100 TFLOP/s、带宽 1 TB/s 的 GPU，运行 Arithmetic Intensity 为 25 FLOPs/Byte 的 Operator，判断瓶颈和理论性能上界。
7. 为什么增大 Batch Size 通常有助于 Inference Throughput？有哪些潜在缺点？
8. 为什么标准自回归生成不能将所有未来 Token 独立同时生成？
9. 为什么增加 GPU 数量不能保证线性加速？
10. 当 Python 执行 torch.matmul(a,b) 时，描述从 Python API 到 GPU Hardware 的典型执行路径。

个人验收标准（非官方）：90–100 熟练掌握；80–89 可以继续；70–79 需要补充；70 以下建议复习系统基础。

## 15. Technical Interview Training

下列为模拟技术面试问题，不是公司真实题库：

- What is the difference between compute-bound and memory-bound workloads?
- Why is matrix multiplication suitable for GPU acceleration?
- Why does increasing the number of GPUs not always improve training performance linearly?
- Why can autoregressive LLM decoding be memory-bandwidth bound?
- How would you estimate the memory requirements of a large language model during training and inference?

先用中文解释，再用英文表达定义、公式推导、假设条件和工程权衡。

## 16. Hands-on Practice

- [ ] 运行第 13 节 CPU/GPU Benchmark，填入实际数据。
- [ ] 分析不同矩阵尺寸下的 Speedup。
- [ ] 在固定矩阵大小时改变 Data Type，记录精度和设备设置。
- [ ] 对不同参数量的模型，估算权重存储需求。
- [ ] 使用 Roofline 公式分析不同 Arithmetic Intensity 工作负载。

## References

- [CMU 11-868 Fall 2026 official syllabus](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)
- [Lecture 01 official slides](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-01-intro.pdf)
- [PyTorch CUDA Semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Programming Massively Parallel Processors, 4th Edition](https://www.oreilly.com/library/view/programming-massively-parallel/9780323984638/)

官方课件为课程主题和顺序的依据。显存估算、算术强度、Roofline、Amdahl's Law、架构图、代码实验与模拟面试问题属于独立补充，示例不是实测。本笔记未复制官方课件或提供官方作业完整答案。

**Next:** Lecture 02 — GPU Programming Basics 1。官方预习指定教材第 2–4 章。
