# 第 07 课 — Transformer 模块（Transformer Block）

[English](07-Transformer-Block.md) | [简体中文](07-Transformer-Block.CN.md)

[目录](README.CN.md) · [← 06](06-Multi-Head-Attention.CN.md) · [08 →](08-Positional-Encoding-RoPE.CN.md)

## 概览（Overview）

前几节分别建立了词元嵌入（Token Embedding）、前馈网络（FFN）和多头注意力（MHA）。本课将它们组装成完整的解码器模块（Decoder Block）。Block 是 Decoder-only LLM 内部重复堆叠的计算单元；完整模型还包括输入嵌入、位置信息、现代架构中常见的最终归一化以及 LM Head。

## 为什么要学（Motivation）

只记住 Attention 公式不足以理解 LLM。模型的大量参数可能位于 FFN，归一化和残差路径又影响深层网络的训练稳定性。优秀的 AI Engineer 应能追踪每一步张量形状，找到故障发生在哪个组件，而不是把 Transformer 当作黑盒。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 理解残差流和 Decoder Block 的两个子层。
2. 推导 LayerNorm、RMSNorm，并手算实例。
3. 理解残差连接和梯度路径。
4. 比较 Pre-Norm 与 Post-Norm。
5. 推导普通与门控 FFN 的形状和参数量。
6. 完成完整 Block 手算，并阅读真实代码。

## Part 1 — 残差流与模块架构

残差流（residual stream）是贯穿各个 Block 的隐藏向量序列。它起源于模型的输入表示。现代常见的前置归一化 Decoder Block 有两个分支：因果自注意力与逐位置 FFN。前者在位置之间传递信息，后者在每个位置内部进行非线性特征变换。

设 X 的形状为 $`[B,T,d]`$，Pre-Norm Block 计算：

```math
\begin{aligned}
U&=\operatorname{Norm}_1(X),\\
A&=\operatorname{CausalMHA}(U),\\
Y&=X+A,\\
V&=\operatorname{Norm}_2(Y),\\
F&=\operatorname{FFN}(V),\\
Z&=Y+F.
\end{aligned}
```

B 为批大小，T 为序列长度，d 为模型宽度。为了进行逐元素残差相加，A、Y、F、Z 都必须为 $`[B,T,d]`$。内部的 QKV 与 FFN 张量可以有不同宽度。这里用 V 表示归一化后的 Y，不要与 Attention 内部的 Value 投影混淆。

```mermaid
flowchart TD
  X["Input X: B,T,d"] --> N1["Norm 1"]
  N1 --> A["Causal multi-head attention"]
  X --> R1["Residual add"]
  A --> R1
  R1 --> N2["Norm 2"]
  N2 --> F["Position-wise FFN"]
  R1 --> R2["Residual add"]
  F --> R2
  R2 --> Z["Output Z: B,T,d"]
```

标准 Decoder-only Block 不包含 Encoder-Decoder 的交叉注意力（Cross-Attention）。原始 Transformer 的 Decoder 包含交叉注意力；现代 Decoder-only 架构与它有关，但不是完全相同的结构。

## Part 2 — 归一化（Normalization）

不同层和位置的中间激活幅度可能发生变化。归一化在下一次变换前控制其尺度。它不同于 Attention 的概率归一化，也不会在不同 token 位置之间混合数据。

对宽度 d 的隐藏行向量 x，层归一化（LayerNorm）沿特征轴计算均值与总体方差：

```math
\begin{aligned}
\mu&=\frac1d\sum_{i=1}^d x_i,\\
\sigma^2&=\frac1d\sum_{i=1}^d(x_i-\mu)^2,\\
\operatorname{LN}(x)_i&=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta_i.
\end{aligned}
```

Gamma、Beta 是逐特征可训练缩放和平移参数；Epsilon 防止除零。取 x=[3,4]，gamma=[1,1]、beta=[0,0]，教学例子中暂忽略 epsilon：

```math
\mu=3.5,\quad \sigma^2=0.25,\quad \operatorname{LN}(x)=[-1,1].
```

均方根归一化（Root Mean Square Normalization，RMSNorm）使用不去均值的均方根：

```math
r(x)=\sqrt{\frac1d\sum_{i=1}^d x_i^2+\varepsilon},\qquad
\operatorname{RMSNorm}(x)_i=\gamma_i\frac{x_i}{r(x)}.
```

相同输入的结果为：

```math
r(x)=\sqrt{\frac{9+16}{2}}=\sqrt{12.5},\quad
\operatorname{RMSNorm}(x)\approx[0.848528,1.131371].
```

RMSNorm 不减均值。两种方法均使用每个 token 自身的特征，而不是批次统计量。缩放参数为一且 epsilon 可忽略时，RMSNorm 输出的均方为一，但均值不一定为零。接近零的激活需要注意 epsilon 与数据类型；实现通常用更高精度累计统计量。归一化本身并不能保证训练稳定。

## Part 3 — 残差连接与梯度

残差分支计算 $`y=x+F(x)`$，F 是学习到的变换。当 F 输出零时，输入可以原样通过。使用列向量雅可比记法，根据链式法则：

```math
\frac{\partial y}{\partial x}=I+J_F(x),\qquad
\nabla_xL=(I+J_F(x))^\top\nabla_yL.
```

单位矩阵项提供一条直接梯度路径，此外还有分支梯度。这有助于深层网络学习对输入的修改，而不是每层都重新构造输入。不过它并不从数学上保证梯度不消失，因为分支贡献也可能抵消直接贡献。

前置归一化（Pre-Norm）将归一化放在残差分支内部：

```math
y=x+F(\operatorname{Norm}(x)).
```

后置归一化（Post-Norm）在残差相加后进行归一化：

```math
y=\operatorname{Norm}(x+F(x)).
```

Pre-Norm 的残差梯度包含归一化外部的单位矩阵项；Post-Norm 的归一化雅可比会乘上残差的导数。两者的差别会影响深层网络优化。原始 Transformer 使用 Post-Norm，许多现代 Decoder-only LLM 使用 Pre-Norm 加最终归一化。不能随意更改训练好模型的归一化位置并期望输出不变。

## Part 4 — Block 内部的 FFN

使用行向量记法，标准 FFN 将宽度 d 扩展为 m 再缩回 d：

```math
\operatorname{FFN}(x)=\phi(xW_{\mathrm{up}}+b_{\mathrm{up}})W_{\mathrm{down}}+b_{\mathrm{down}},
```

$`W_{\mathrm{up}}`$ 形状为 $`[d,m]`$，$`W_{\mathrm{down}}`$ 为 $`[m,d]`$，激活函数可以是 ReLU 或 GELU。许多现代 LLM 使用三个投影构成的门控变体 SwiGLU：

```math
\begin{aligned}
g&=xW_g,\qquad u=xW_u,\\
\operatorname{SiLU}(g)&=g\odot\sigma(g),\qquad \sigma(a)=\frac{1}{1+e^{-a}},\\
\operatorname{SwiGLU}(x)&=(\operatorname{SiLU}(g)\odot u)W_d.
\end{aligned}
```

Gate、Up 投影形状均为 $`[d,m]`$，Down 为 $`[m,d]`$。逐元素乘积允许门控分支根据输入调节另一分支。忽略偏置，普通 FFN 有 $`2dm`$ 个权重，门控 FFN 有 $`3dm`$ 个权重。若希望参数预算相近，门控 FFN 可采用普通 FFN 约三分之二的中间宽度，再根据硬件需求取整。

例如 $`d=4096`$、$`m=11008`$，门控 FFN 有 135,266,304 个权重（FP16 下约 258 MiB）。同一 d 的普通 MHA 四个投影有 67,108,864 个权重，不计偏置。实际架构不同，GQA 会进一步减少 K/V 投影参数。FFN 扩宽同时影响模型能力和计算开销。

## Part 5 — 完整 Block 手算实例（Integrated Example）

采用刻意简化的模型：一个 token，$`d=m=2`$，RMSNorm 缩放为一，epsilon 忽略，Attention 和 FFN 投影均为单位矩阵，无偏置。这是数学教学实例而非训练模型。只有一个允许的键时，Softmax 必定为 [1]；位置零的 RoPE 旋转也是恒等变换。

第一步：归一化输入。

```math
X=[3,4],\qquad U=\operatorname{RMSNorm}(X)\approx[0.848528,1.131371].
```

第二步：因果注意力中 $`Q=K=V=U`$，只有一个键。注意力权重为一，输出投影为单位矩阵，所以 $`A=U`$。加上残差：

```math
Y=X+U\approx[3.848528,5.131371].
```

第三步：Y 是 X 的正比例缩放，在忽略 epsilon 的教学设定下 RMSNorm 再次得到相同向量。

```math
V=\operatorname{RMSNorm}(Y)\approx[0.848528,1.131371].
```

第四步：Gate、Up、Down 投影为单位矩阵，FFN 第 i 项等于 $`\operatorname{SiLU}(V_i)V_i`$。

```math
F_i=\frac{V_i^2}{1+e^{-V_i}},\qquad F\approx[0.504186,0.967797].
```

第五步：加第二条残差。

```math
Z=Y+F\approx[4.352714,6.099168].
```

残差流宽度始终为 2，但每个分支都会改变数值。多个 token 时 Attention 不再如此简单，两条残差公式仍然成立。堆叠多层时，当前 Z 成为下一层 X。最终隐藏状态才通过 LM Head 变成词表 logits，而不是每次残差相加就计算概率。

## Part 6 — 代码阅读与排错

阅读 fundamentals.py 的 Block.forward：attn_norm 归一化输入，Attention 返回输出和 KV Cache，第一次残差相加更新 x，ffn_norm 再归一化，Gate/Up/Down 形成第二分支。代码使用 nn.RMSNorm、F.silu，可与 Attention 计算分开检查。通过原有工程实践中固定版本的 LlamaDecoderLayer 对照计算顺序与残差位置。

一个实用的不变量是将两个分支的输出投影置零后，Pre-Norm Block 应变成恒等函数。可在本章环境运行以下测试：

```python
import torch
from fundamentals import Block

block = Block(width=8, query_heads=2, kv_heads=1).eval()
x = torch.randn(2, 3, 8)
with torch.no_grad():
    block.attention.output.weight.zero_()
    block.down.weight.zero_()
    y, cache = block(x)
assert y.shape == x.shape
assert torch.equal(y, x)
```

测试保留归一化与输入投影，仅检查残差布局，不代表验证了所有 Attention 行为。数值排错时记录逐层激活 RMS、最大绝对值、训练梯度范数，定位非有限值最先出现在归一化、Attention 还是 FFN。在修改 epsilon、精度或架构前，先用小规模 FP32 参考对照。

## 工程实践

比较 Block.forward 和[`LlamaDecoderLayer` 的固定版本源码](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py)。将两个残差分支置零，验证输出等于输入。改变归一化位置会改变激活统计量和检查点兼容性。残差有助于梯度传播，数值稳定性仍需单独验证。

阅读共享实现中的 `Block`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_logits_causality_and_tying
```

## 课程总结（Summary）

Decoder Block 结合残差流、因果 Attention、归一化及逐位置非线性 FFN。Attention 跨位置传递信息，FFN 加工每个位置，残差加法维持模型宽度。LayerNorm 去均值再缩放，RMSNorm 不去均值。Pre-Norm 与 Post-Norm 的前向和梯度路径不同。SwiGLU 使用一个可学习投影门控另一个投影。

## 知识检查（Knowledge Checks）

1. 在单位缩放、零平移、忽略 epsilon 的条件下，手算 [2,0] 的 LayerNorm、RMSNorm。
2. $`d=768`$、$`m=2048`$ 时，不计偏置，推导门控 FFN 的参数量。
3. 为什么残差分支的最终输出必须为模型宽度，而内部维度可以不同？
4. 为什么更改 Pre-Norm 为 Post-Norm 会改变已训练检查点的函数？
5. 验证恒等分支测试，再扰动未来 token，检查较早位置的隐藏状态是否变化。

## 面试题

1. 前置归一化和后置归一化有什么区别？如何定位激活爆炸？

[参考答案](Interview-Answers.CN.md#lesson-07)

## 一手参考资料

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [RMSNorm](https://arxiv.org/abs/1910.07467)
- [SwiGLU](https://arxiv.org/abs/2002.05202)
