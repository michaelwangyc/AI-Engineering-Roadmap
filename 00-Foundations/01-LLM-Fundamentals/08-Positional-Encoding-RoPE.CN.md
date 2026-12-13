# 第 08 课 — 位置编码与 RoPE（Positional Encoding & RoPE）

[English](08-Positional-Encoding-RoPE.md) | [简体中文](08-Positional-Encoding-RoPE.CN.md)

[目录](README.CN.md) · [← 07](07-Transformer-Block.CN.md) · [09 →](09-Modern-LLM-Architecture.CN.md)

## 概览（Overview）

Self-Attention 比较各位置的内容，但语言具有顺序：dog bites man 和 man bites dog 包含相同单词，含义却不同。本课解释 Transformer 如何表示顺序，并推导现代 Decoder-only 模型常用的旋转位置嵌入（RoPE）。

## 为什么要学（Motivation）

位置信息影响 Attention、上下文长度、缓存解码及检查点兼容性。若模型处理完整 prompt 正常，而逐 token 追加时出错，RoPE 与位置偏移就是重要排查对象。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 理解置换等变性，以及因果掩码能表达什么、不能表达什么。
2. 学习绝对、正弦及相对位置表示。
3. 推导二维旋转矩阵和 RoPE。
4. 完成 RoPE 手算，证明相对位置恒等式。
5. 比较 ALiBi 与上下文扩展方法。
6. 通过代码验证 RoPE，排查 KV Cache 的位置错误。

## Part 1 — 为什么仅有内容不够？

不带位置机制和掩码的自注意力具有置换等变性（permutation equivariance）：重新排列输入行，输出也按相同方式排列。设 P 为置换矩阵，X 为原始隐藏状态。逐位置共享投影给出：

```math
Q'=PQ,\quad K'=PK,\quad V'=PV.
```

因此

```math
Q'(K')^\top=P(QK^\top)P^\top.
```

逐行 Softmax 保持对应的行列置换关系，所以

```math
\operatorname{Attn}(PX)=P\operatorname{Attn}(X).
```

这并非说输出序列完全不变，而是说除输入排列外，该层没有内在的绝对顺序偏好。固定因果掩码（Causal Mask）只允许读取较早位置，打破任意置换等变性，因此即使没有显式位置编码，因果注意力也可能学习某些顺序信息。然而，可见性并不直接给出数值化的相对距离，位置机制为模型提供额外结构。

## Part 2 — 绝对位置嵌入（Absolute Position Embedding）

可学习的绝对位置表 $`P_{\mathrm{emb}}`$ 形状为 $`[L_{\max},d]`$，$`L_{\max}`$ 是配置的最大位置数。在位置 p，将该行与词元向量相加：

```math
x_p=e_{\mathrm{token}(p)}+P_{\mathrm{emb}}[p,:].
```

这增加 $`L_{\max}\times d`$ 个可训练参数，使相同 token 位于不同位置时具有不同的初始表示。例如 token 向量 [1,2]，位置零向量 [.1,.2]，位置一向量 [.3,-.1]，相加分别得 [1.1,2.2] 和 [1.3,1.9]。如果不扩展表或模型，超出已学习表范围的位置无定义。

原始 Transformer 使用正弦位置编码（Sinusoidal Positional Encoding），无需学习位置表：

```math
\begin{aligned}
PE(p,2i)&=\sin(p/10000^{2i/d}),\\
PE(p,2i+1)&=\cos(p/10000^{2i/d}).
\end{aligned}
```

p 为位置编号，i 为频率对索引。$`d=4`$ 时，两组角频率分别为每 token 1 和 .01 弧度，因此

```math
\begin{aligned}
PE(0)&=[0,1,0,1],\\
PE(1)&\approx[0.841471,0.540302,0.010000,0.999950].
\end{aligned}
```

不同频率提供不同尺度的位置变化。由三角函数加法恒等式，固定相对位移可以用正弦余弦对的线性变换表示。公式虽然能计算训练长度之外的位置，却不能保证模型在这些位置上的质量。

## Part 3 — 相对位置与旋转矩阵

相对位置方法（Relative Position）表示查询位置 p 和键位置 q 的距离，而不完全依赖绝对坐标。RoPE（Rotary Position Embedding）对投影后的 Q/K 各特征对执行依赖位置的旋转。

采用二维列向量，逆时针旋转角 theta 的矩阵为：

```math
R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}.
```

旋转 [a,b] 得 [a cos(theta)−b sin(theta), a sin(theta)+b cos(theta)]。该矩阵正交（orthogonal）：

```math
R(\theta)^\top R(\theta)=I,\qquad R(\theta)^\top=R(-\theta).
```

因此旋转保持向量范数。连续旋转的角度相加：

```math
R(\alpha)R(\beta)=R(\alpha+\beta).
```

RoPE 为不同特征对选择不同角频率。设偶数头宽 $`d_h`$，基数 b（常见为 10000，具体依赖检查点）：

```math
\omega_j=b^{-2j/d_h},\qquad j=0,\ldots,d_h/2-1.
```

对于位置 p，第 j 个特征对旋转 $`p\omega_j`$。完整变换 $`R_p`$ 是各对旋转矩阵构成的分块对角矩阵（block-diagonal matrix）。实际通常直接计算 sin/cos 与逐对乘法，不显式构建完整矩阵。

## Part 4 — 推导 RoPE 为什么编码相对位置

设 $`q_p`$、$`k_q`$ 为位置 p、q 上未旋转的内容向量。注意这里 p 和 q 是位置编号，$`q_p`$ 是查询向量。采用列向量记法，旋转后的匹配分数为：

```math
\begin{aligned}
\tilde q_p^\top \tilde k_q
&=(R_pq_p)^\top(R_qk_q)\\
&=q_p^\top R_p^\top R_q k_q\\
&=q_p^\top R_{q-p} k_q.
\end{aligned}
```

每对特征中 $`R(p\omega_j)^\top R(q\omega_j)=R((q-p)\omega_j)`$。因此在内容向量固定的前提下，匹配分数中的位置相关部分只依赖相对位移。它并不意味着移动整个序列后上下文 Q/K 完全不变：前面层、掩码与可访问上下文均可能改变内容。

RoPE 在计算 Attention 分数前旋转 Q 和 K，一般不旋转 V，因为位置机制通过匹配分数体现。Softmax、缩放及因果掩码仍然需要执行。

## Part 5 — RoPE 完整数值实例

为了方便手算，只使用一个二维特征对，取教学频率 $`\omega=\pi/2`$。未旋转的查询和键均为 $`[1,0]^\top`$。位置 p=2、q=3 时，

```math
\tilde q_2=R(\pi)\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}-1\\0\end{bmatrix},\qquad
\tilde k_3=R(3\pi/2)\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}0\\-1\end{bmatrix}.
```

点积为零。相对位置公式也得到相同结果：

```math
[1,0]R(\pi/2)\begin{bmatrix}1\\0\end{bmatrix}=0.
```

键在位置 4 时，旋转角为 $`2\pi`$，得到 $`[1,0]^\top`$，与位置 2 的查询点积为 −1。在内容向量固定时，两个位置同时移动相同偏移不会改变旋转后的分数。实际因果注意力仍然会屏蔽未来的键；这个例子只隔离位置分数，暂不考虑掩码。

真实模型包含多种频率。若 $`d_h=4`$、base=10000、向量为 [1,0,1,0]，位置一对相邻特征分别旋转 1 和 .01 弧度：

```math
\operatorname{RoPE}(x,1)\approx[0.540302,0.841471,0.999950,0.010000].
```

输入和输出范数均为 $`\sqrt{2}`$（忽略舍入误差）。注意区别于 Part 2 加到输入向量上的正弦位置编码。

## Part 6 — ALiBi、长上下文与外推

ALiBi（Attention with Linear Biases）是另一类相对位置机制。对正斜率 $`m_h`$ 的因果注意力头 h，可用距离偏置惩罚较远的历史位置：

```math
S_{ij}^{(h)}=\frac{q_i k_j^\top}{\sqrt{d_h}}-m_h(i-j),\qquad j\le i.
```

它直接添加依赖距离的分数偏置，而不旋转 Q/K。不同头可使用不同斜率。

RoPE 可以计算超过训练长度的位置，但模型可能因为面对不同的位置分布和旋转而出现质量下降。位置插值（Position Interpolation）近似将扩展位置映射回原范围。设原始长度 L、目标长度 L'，一种示意缩放为：

```math
p'=p\frac{L}{L'}.
```

这样会改变相对角度增量，可能需要继续训练或校准。其他缩放方法以不同方式调整频率，并非随意互换或所有模型都支持。增大配置上下文上限，也不能消除 Prefill 的平方级计算和 KV Cache 的线性增长。应在不同位置测试检索准确率、长距离任务、短上下文回归和服务资源限制。

## Part 7 — 实现及 KV Cache 正确性

fundamentals.py 中共享 rope 函数处理 $`[B,H,T,d_h]`$ 张量，并旋转相邻通道。它先构建位置和频率，将 cos、sin 广播到对应轴，然后交错拼接旋转结果。部分生产实现对头宽度的前后两半进行配对，而不是相邻通道配对。适当改变基底后，两种布局都可表示旋转；但检查点的投影权重必须符合相应约定。

使用本实验的相邻配对约定：

```python
import torch
from fundamentals import rope

x = torch.tensor([[[[1., 0., 1., 0.]]]])
y = rope(x, torch.tensor([1]))
expected = torch.tensor([[[[0.540302, 0.841471,
                           0.999950, 0.010000]]]])
assert torch.allclose(y, expected, atol=1e-6)
assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1))
```

KV Cache 保存的是旋转后的 Key。若 Prefill 已处理位置 0、1、2、3 的四个 token，新 token 的 Q/K 必须使用位置 4。如果错误地从零重新编号，即使张量形状正确，logits 也可能错误。已有缓存键不能再次旋转。位置偏移还必须符合 Padding、Packing、Sliding Window 等服务语义；本章实验使用无 Padding 的完整历史。

对比完整序列与逐 token 或多 token 分块解码的 logits，必须保证位置一致。定位首次出现差异的步骤，而不是只比较最终生成文本。在本地副本故意重置位置偏移，测试一致性断言是否失败。验证相对位置时固定输入向量，对两位置同时平移后比较分数，并采用适合数据类型的误差容限。

## 工程实践

实验配对相邻通道，固定版本 Llama 源码则对半配对；更改配对约定需要兼容的投影权重。缓存中的键已经旋转，因此新键和查询必须用带偏移的绝对位置旋转。增大配置窗口仍可能降低质量；应用 RoPE 缩放后，应按位置和长度分层评估准确性。

阅读共享实现中的 `rope`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_rope_relative_position
```

## 课程总结（Summary）

位置机制让 Attention 具有显式顺序或距离结构。可学习绝对位置嵌入使用位置表，正弦编码加上多频率向量，RoPE 旋转 Q/K 特征对以产生依赖相对位置的点积，ALiBi 添加距离偏置。因果掩码仍决定可见性。上下文扩展必须实测，缓存解码要保持训练时的位置约定和正确偏移。

## 知识检查（Knowledge Checks）

1. 解释无掩码时的置换等变性，为什么固定因果掩码改变该结论？
2. 正弦编码 $`d=4`$ 时，推导两个频率和位置零向量。
3. 证明 $`R(a)^\top R(b)=R(b-a)`$，再应用于两组 RoPE 特征对。
4. 为什么旋转保持范数，却不意味着 Attention 分数保持不变？
5. 模型 Prefill 正常，但第一次缓存 Decode 后失败。列出与位置相关的假设，并设计完整与缓存路径的一致性回归测试。

## 面试题

1. 为何 RoPE 能编码相对位置？为何预填充正常而增量解码失效？

[参考答案](Interview-Answers.CN.md#lesson-08)

## 一手参考资料

- [Transformer sinusoidal positions](https://arxiv.org/abs/1706.03762)
- [RoFormer](https://arxiv.org/abs/2104.09864)
- [Position interpolation](https://arxiv.org/abs/2306.15595)
- [ALiBi](https://arxiv.org/abs/2108.12409)
