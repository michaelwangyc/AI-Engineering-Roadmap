# 第 05 课 — 自注意力与 QKV（Self-Attention & QKV）

[English](05-Self-Attention.md) | [简体中文](05-Self-Attention.CN.md)

[目录](README.CN.md) · [← 04](04-Neural-Networks.CN.md) · [06 →](06-Multi-Head-Attention.CN.md)

## 概览（Overview）

前几节已经解释了文字怎样变成向量、神经网络怎样加工向量。但逐位置前馈网络（position-wise FFN）不能直接让不同 token 交换信息。自注意力（Self-Attention）解决这一问题：每个位置根据当前输入决定应该读取哪些位置的向量，再进行加权聚合。

## 为什么要学（Motivation）

Attention 是 Transformer、上下文隐藏状态、因果生成（causal generation）、KV Cache 和推理性能的基础。AI Engineer 必须区分可训练的投影参数与输入决定的注意力权重，并能够排查掩码、数值稳定性和上下文长度问题。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 从加权聚合和相似度建立直觉。
2. 从输入隐藏状态推导 Q、K、V。
3. 推导缩放点积注意力（Scaled Dot-Product Attention），理解缩放和掩码。
4. 手算一个因果注意力实例的全部矩阵。
5. 实现 Attention，验证因果性，分析时间和空间。
6. 理解优化内核为什么不改变注意力的数学定义。

## Part 1 — 为什么需要上下文信息？

比较 I deposited money at the bank 和 I walked along the river bank。假设 bank 的 Token ID 相同，那么初始嵌入也相同。逐位置函数对相同向量的输出相同，无法仅靠该向量区分银行和河岸。网络需要从前后文的不同位置读取信息。Decoder 在当前位置只能读取自己及之前的 token，双向 Encoder 还可以读取后文。Attention 提供可学习的上下文建模机制，但并不保证一定正确消歧。

最简单的信息聚合是加权平均（weighted aggregation）。假设两个值向量为 v₁=[2,0]、v₂=[0,4]，权重分别为 0.25 和 0.75：

```math
o=0.25v_1+0.75v_2=[0.5,3].
```

输出包含两个来源的信息。问题是如何从当前输入自动决定权重，而不是手动设定。点积（dot product）衡量表示空间中的对齐程度；可学习投影则让这个空间适应任务。Attention 为每个查询位置单独计算一组权重。

## Part 2 — Query、Key、Value

查询（Query，Q）用来寻找信息，键（Key，K）用于计算来源位置的匹配分数，值（Value，V）负责承载被读取的内容。可类比数据库查询，但不同于精确匹配的数据库键，Attention 的键是可训练向量，匹配是软性的。

全课使用行向量约定。设序列长度为 T，模型宽度为 d，查询与键宽度为 $`d_k`$，值宽度为 $`d_v`$。输入矩阵 X 的投影为：

```math
\begin{aligned}
X&\in\mathbb{R}^{T\times d},\\
W_Q,W_K&\in\mathbb{R}^{d\times d_k},\quad W_V\in\mathbb{R}^{d\times d_v},\\
Q&=XW_Q,\quad K=XW_K,\quad V=XW_V.
\end{aligned}
```

W 矩阵是各位置共享的可训练参数，Q、K、V 是当前输入在当前层产生的激活（activations）。第 i 个查询与第 j 个键的点积为：

```math
q_i k_j^\top=\sum_{\ell=1}^{d_k}q_{i\ell}k_{j\ell}.
```

Q 和 K 使用不同投影，使匹配可以不对称：某位置希望寻找的内容不一定等于它提供给其他位置的内容。V 独立投影则允许匹配特征和传递信息不同。这是架构设计，而非所有注意力变体都必须遵循的数学要求。自注意力的 QKV 来源相同；交叉注意力（Cross-Attention）的 Q 来自一个序列，K/V 来自另一个序列。

## Part 3 — 缩放点积注意力

把所有查询与键的分数放入矩阵：

```math
S=\frac{QK^\top}{\sqrt{d_k}}\in\mathbb{R}^{T\times T}.
```

第 i 行对应查询位置，第 j 列对应来源键。为什么除以平方根？简化假设 q、k 各分量彼此独立、均值为零、方差为一，则

```math
\begin{aligned}
\mathbb{E}[q_\ell k_\ell]&=0,\\
\operatorname{Var}(q_\ell k_\ell)&=\mathbb{E}[q_\ell^2]\mathbb{E}[k_\ell^2]=1,\\
\operatorname{Var}(qk^\top)&=d_k,\\
\operatorname{Var}(qk^\top/\sqrt{d_k})&=1.
\end{aligned}
```

分数绝对值过大可能导致 Softmax 饱和，有效梯度变小。上述缩放控制简化假设下的典型幅度；实际训练后的分量并不一定独立。

每个查询行单独归一化，而不是整个矩阵一起归一化。

完整的注意力公式可以写为：

```math
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}_{\mathrm{row}}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
```

对允许访问的键 j：

```math
A_{ij}=\frac{\exp(S_{ij}+M_{ij})}{\sum_{r=1}^{T}\exp(S_{ir}+M_{ir})},\qquad O=AV.
```

M 为加法掩码（additive mask）。Decoder 的因果掩码（causal mask）为：

```math
M_{ij}=\begin{cases}0,&j\le i,\\-\infty,&j>i.\end{cases}
```

负无穷的指数为零，因此未来位置权重为零。不能把禁止的分数直接乘零，因为 $`\exp(0)=1`$。Padding Mask 还可屏蔽填充键。如果一整行都被屏蔽，朴素 Softmax 无定义，必须按实现约定处理。稳定 Softmax 在取指数前减去允许分数的最大值。

## Part 4 — 完整手算实例（Worked Example）

取两个 token 向量，模型宽度及头宽均为 2，采用简单的教学投影矩阵：

```math
X=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad W_Q=W_K=I_2,\quad W_V=\begin{bmatrix}2&0\\0&4\end{bmatrix}.
```

第一步：投影。

```math
Q=K=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad V=\begin{bmatrix}2&0\\0&4\end{bmatrix}.
```

第二步：计算匹配分数。例如第二个查询与第一个键点积为 0，与第二个键点积为 1。

```math
QK^\top=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad S=\begin{bmatrix}1/\sqrt{2}&0\\0&1/\sqrt{2}\end{bmatrix}.
```

第三步：屏蔽未来位置。第一个查询不能读取第二个键。

```math
S+M=\begin{bmatrix}1/\sqrt{2}&-\infty\\0&1/\sqrt{2}\end{bmatrix}.
```

第四步：逐行 Softmax。由于 $`e^{1/\sqrt{2}}\approx2.0281`$，

```math
A=\begin{bmatrix}
1&0\\
\frac{1}{1+e^{1/\sqrt{2}}}&\frac{e^{1/\sqrt{2}}}{1+e^{1/\sqrt{2}}}
\end{bmatrix}
\approx\begin{bmatrix}1&0\\0.330238&0.669762\end{bmatrix}.
```

第五步：聚合值向量。

```math
O=AV\approx\begin{bmatrix}2&0\\0.660477&2.679046\end{bmatrix}.
```

第一行仅使用自己的值向量，第二行融合两个位置。注意输出是 $`T\times d_v`$，不是 $`T\times T`$；后者是权重矩阵。真实模型的投影矩阵通常不是单位矩阵，上述权重只是教学算例而非模型实测。

## Part 5 — 实现与正确性验证

共享文件 fundamentals.py 的 causal_attention 是等长因果注意力的 NumPy 参考实现。逐行追踪：Q 乘以 K 的转置、缩放、应用下三角布尔掩码、沿最后一维归一化、乘以 V。在章节目录安装共享依赖后运行：

```python
import numpy as np
from fundamentals import causal_attention

x = np.eye(2)
q, k = x, x
v = x @ np.diag([2., 4.])
out, weights = causal_attention(q, k, v)
assert np.allclose(weights.sum(axis=-1), 1)
assert weights[0, 1] == 0
assert np.allclose(out[0], [2., 0.])
assert np.allclose(out[1], [0.660477, 2.679046], atol=1e-6)
```

使用下方工程实践中的 PyTorch SDPA 对照测试。再设计至少三个位置的实验，扰动未来 token 的 K/V，验证较早的输出行完全不受影响；测试不相等的值宽度及绝对值较大的有限分数，确认有效行权重和为一。不同库的布尔掩码约定可能不同，要看 API 而不是靠直觉。

## Part 6 — 复杂度与实际限制

计算 $`QK^\top`$ 需要 $`\mathcal O(T^2d_k)`$ 运算，AV 需要 $`\mathcal O(T^2d_v)`$ 运算。显式分数矩阵每头需要 $`\mathcal O(T^2)`$ 元素。当 $`d_k=d_v=d_h`$，注意力运算为 $`\mathcal O(T^2d_h)`$。QKV 投影还需要 $`\mathcal O(Td(2d_k+d_v))`$，不要把投影开销和注意力矩阵开销混为一谈。序列从 2048 增至 4096，单头稠密分数从 4,194,304 增至 16,777,216；FP16 下仅分数存储就从 8 MiB 增至 32 MiB。

FlashAttention 通过分块（tiling）和在线 Softmax 减少中间矩阵物化和显存读写，在浮点误差范围内保持稠密注意力数学等价。它通常并不会把稠密注意力算术复杂度变成线性。滑动窗口或稀疏注意力改变可访问位置，具有不同的质量和成本权衡。Decode 阶段查询长度可能只有 1，而键长度不断增长；KV Cache 避免重复计算旧投影，并不消除对历史的扫描（第 12 课）。

注意力权重也不自动等同于可靠的模型解释：V、输出投影和后续层同样影响决策。可将权重作为诊断信号，但不能据此断言模型完成了特定推理步骤。

## 工程实践

朴素分数计算和加权求和的复杂度为 $`\mathcal O(T^2d_h)`$，每个头显式保存分数需要 $`\mathcal O(T^2)`$ 空间。阅读 SDPA 掩码约定：布尔值 True 表示允许参与。扰动未来 token 并与 NumPy 实现比较。长序列可用融合分块内核（fused tiled kernel）避免保存整个分数矩阵，同时保留稠密注意力。

阅读共享实现中的 `causal_attention`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_attention_matches_torch
```

## 从投影到上下文向量

```mermaid
flowchart LR
    X[Input hidden states] --> Q[Query projection]
    X --> K[Key projection]
    X --> V[Value projection]
    Q --> S[Scaled dot products]
    K --> S
    S --> A[Causal mask and row softmax]
    A --> O[Weighted sum]
    V --> O
```

输出投影前，每一行输出都是值向量的凸组合（convex combination）。给一行所有可见分数加上同一个常数，该常数会在 softmax 中抵消。若把应遮蔽的 logits 乘以零，它们反而会得到有限的分数，仍可能取得非零权重。

## 课程总结（Summary）

Attention 用可学习 Q/K 投影产生依赖输入的权重，再聚合 V。正确顺序是缩放、Softmax 前屏蔽非法键、逐行归一化、乘以 V。因果掩码防止未来信息泄露。稠密分数复杂度随序列长度平方增长，优化内核可降低内存开销而不一定改变数学计算量。

## 知识检查与练习（Knowledge Checks）

1. $`X\in\mathbb{R}^{5\times768}`$，$`W_Q\in\mathbb{R}^{768\times64}`$，$`W_K\in\mathbb{R}^{768\times64}`$，$`W_V\in\mathbb{R}^{768\times32}`$，推导 Q、K、V、分数、输出形状。
2. 去掉 Part 4 的因果掩码重新计算，解释为何第二行不变而第一行改变。
3. 在简化假设下，推导除以 $`d_k`$ 而非其平方根为何使方差变为 $`\frac{1}{d_k}`$。
4. 实现未来 token 扰动测试，解释为什么形状测试不足以验证因果性。
5. 用英文解释：参数量不变时，为什么上下文变长仍会增加延迟？

## 面试题

1. 为什么除以头维度的平方根？如何用测试区分方向反了的因果掩码和维度错误？

[参考答案](Interview-Answers.CN.md#lesson-05)

## 一手参考资料

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
