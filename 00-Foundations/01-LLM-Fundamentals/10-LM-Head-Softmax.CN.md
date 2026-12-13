# 第 10 课 — 语言模型输出层与 Softmax（LM Head & Softmax）

[English](10-LM-Head-Softmax.md) | [简体中文](10-LM-Head-Softmax.CN.md)

[目录](README.CN.md) · [← 09](09-Modern-LLM-Architecture.CN.md) · [11 →](11-Training-Alignment.CN.md)

## 概览（Overview）

Transformer Block 输出隐藏状态而非文字。本课将隐藏状态转换成词表分数，推导稳定概率和训练梯度，并解释生成系统如何选择 token。它连接第 03–09 课的模型架构与之后的训练、推理课程。

## 为什么要学（Motivation）

AI Engineer 必须理解相同 prompt 为什么可能得到不同答案、高 logit 为什么不代表事实可信度、约束解码为什么能改善语法却不能保证语义，以及生成配置如何影响成本与可靠性。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 推导 LM Head、Weight Tying，完成数值实例。
2. 推导 Softmax、稳定 Log-Sum-Exp 和交叉熵梯度。
3. 比较 Greedy、随机采样、Temperature、Top-k、Top-p。
4. 理解 Beam Search 与约束生成。
5. 实现采样，通过实验验证分布而非依赖个例。

## Part 1 — 从 Hidden States 到 Logits

设隐藏状态 H 为 [B,T,d]，B 为批次、T 为位置数、d 为特征宽度。输出权重 W 每行对应一个词表项，形状 [V,d]。忽略偏置：

```math
Z=HW^\top,\qquad Z\in\mathbb{R}^{B\times T\times V}.
```

Z 的每一行包含 V 个实数分数（logits），它们不一定为正，也没有归一化。生成下一个 token 时使用最后一个有效位置的隐藏状态；训练通常并行计算许多位置。权重共享（Weight Tying）让 W 与输入 Embedding 表共用参数。带 padding 的批次中，最后有效位置不一定是数组最后一项。

取玩具词表 [cat,dog,mat,floor]，隐藏行 h=[1,2,3]，输出权重：

```math
W=\begin{bmatrix}0.1&0.2&0.1\\0.2&0.1&0.3\\0.3&0.5&0.4\\0.4&0.1&0.2\end{bmatrix},
```

mat 的分数为 $`1(0.3)+2(0.5)+3(0.4)=2.5`$。全部 logits 为：

```math
z=hW^\top=[0.8,1.3,2.5,1.2].
```

LM Head 将隐藏表示与学习到的输出行进行匹配。Logit 是模型和当前上下文中的相对分数，不是独立且经过校准的可信度。

## Part 2 — Softmax 与数值稳定性

设 logits 为 z、词表大小 V：

```math
p_i=\frac{\exp(z_i)}{\sum_{j=1}^V\exp(z_j)}.
```

指数使权重为正，除以总和使概率和为一。所有分数加同一个常数 c 时，它会抵消：

```math
\frac{e^{z_i+c}}{\sum_j e^{z_j+c}}=\frac{e^{z_i}}{\sum_j e^{z_j}}.
```

在有限精度下，$`e^{1000}`$ 会使普通 float64 溢出。先减最大值 $`m=\max(z)`$：

```math
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},\qquad
\operatorname{LSE}(z)=m+\ln\sum_j e^{z_j-m}.
```

LSE 即对数指数和（Log-Sum-Exp）。对数概率 $`\ln p_i=z_i-\operatorname{LSE}(z)`$，因此不必先产生可能下溢的概率。

对 [1000,1000,999]，平移得到 [0,0,-1]：

```math
p=\frac{[1,1,e^{-1}]}{2+e^{-1}}
\approx[0.422319,0.422319,0.155362].
```

稳定实现仍需要定义全非法行或非有限输入的处理方式。约束解码至少需要一个合法续写，否则应明确报告失败。

## Part 3 — 交叉熵及梯度（Cross-Entropy）

令 y 为正确下一 token ID，q 为独热目标分布。交叉熵：

```math
\begin{aligned}
L&=-\sum_i q_i\ln p_i=-\ln p_y\\
&=\operatorname{LSE}(z)-z_y.
\end{aligned}
```

上一例若目标为第三个 token，损失 $`L=1+\ln(2+e^{-1})\approx1.861995`$。对 LSE 求导：

```math
\frac{\partial\operatorname{LSE}(z)}{\partial z_i}=\frac{e^{z_i}}{\sum_j e^{z_j}}=p_i.
```

所以

```math
\frac{\partial L}{\partial z_i}=p_i-\mathbf{1}[i=y].
```

梯度约为 [0.422319,0.422319,-0.844638]。梯度下降局部提高正确目标分数，降低竞争分数。这是对 logits 的梯度，真实权重通过整个网络接收梯度。将 Softmax 概率而非原始 logits 传给 PyTorch CrossEntropyLoss 是错误：该函数把输入当 logits 再做一次归一化。

## Part 4 — 生成策略与温度

语言模型定义分布，解码器选择 token。贪心解码（Greedy Decoding）取 $`\operatorname{arg\,max}_i z_i`$，在分数与平局规则固定时是确定性的。类别采样（categorical sampling）按概率随机抽取；相同 prompt 的独立随机抽样仍可得到不同回答。

正温度 $`\tau>0`$ 在归一化前除以 logits：

```math
p_i(\tau)=\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}.
```

对 [2,1,0]，$`\tau=1`$ 时约 [.6652,.2447,.0900]；$`\tau=0.5`$ 时为 [.8668,.1173,.0159]；$`\tau=2`$ 时为 [.5065,.3072,.1863]。正温度保持排序但改变集中程度。温度趋零时概率集中于最大分数，直接除以零无定义。API 的 temperature=0 可能采用 Greedy 或其他确定策略。Temperature 不是事实正确性控制器。

Top-k 保留分数最高的 k 个 token，将其他分数屏蔽为负无穷，再归一化。k=2、原概率 [.50,.30,.15,.05] 时变为 [.625,.375,0,0]。平局需要固定选择规则。

Top-p（Nucleus Sampling）保留按概率降序排列后累计质量首次达到 p 的最短前缀，包括跨过阈值的 token。p=.75 时保留 .50 与 .30，归一化成 .625、.375；p=.9 则保留前三个，除以 .95。与 k 不同，候选数量随分布集中程度变化。若采用先温度后 Top-p 的实现，改变操作顺序会改变结果。必须检查具体服务 API。

| 策略 | 使用随机性？ | 主要权衡 |
| --- | --- | --- |
| Greedy | 固定分数和平局规则时否 | 便宜，但可能选择较差的序列路径 |
| Full Sampling | 是 | 多样性与低概率错误 |
| Top-k | 是 | 固定候选数量 |
| Top-p | 是 | 动态候选数量 |
| Beam Search | 通常否 | 多条部分路径，更多计算 |

束搜索（Beam Search）维护若干累计对数概率较高的序列，有时还进行长度调整，不是从下一 token 分布随机抽样。例如首步 A/B 概率 .6/.4，其最佳后继概率分别 .4/.9，两步路径概率分别 .24/.36。Greedy 先选 A；宽度为二的 Beam 可以保留 B，并选更高概率路径。束搜索不保证全局最优，也可能降低多样性。

## Part 5 — 结构化与约束解码

若 API 必须返回 JSON，仅用 Prompt 要求 JSON 不保证语法。语法约束解码（grammar-constrained decoding）追踪已生成前缀的解析器状态。只有 token 的完整解码片段能让状态进入有效可续写状态时才合法。EOS 仅在终止符合语法时可选。抽样前先屏蔽非法候选：

```math
p_i^{\mathrm{allowed}}=
\frac{\mathbf{1}[i\in S]e^{z_i}}{\sum_{j\in S}e^{z_j}}.
```

S 为合法 token 集合，假设非空。本章 constrained_greedy 用有限字符串集合演示原理，不是生产 JSON Grammar。允许 abc、abd 时，前缀 a 之后的完整片段 bc、bd 合法，z 不合法，EOS 也过早。字节级 Tokenizer 可能切断字符或一个 token 含多个语法字符，因此一般不能只按单字符检查。

语法合法不等于语义合法。Schema 可要求整数年龄，业务规则限制范围，数据库还须验证身份。应在模型外验证输出及工具参数，处理截断、停止原因、合法集为空和 Schema 覆盖范围。结构化生成绝不能当作授权机制。

## 综合实现（Integrated Implementation）

在本章目录运行以下例子，使用共享稳定 Softmax 和固定种子的随机数生成器。采样结果是随机观察，不是精确理论概率。

```python
import numpy as np
from fundamentals import softmax

rng = np.random.default_rng(42)
z = np.array([2., 1., 0.])
p = softmax(z)
assert np.allclose(p, softmax(z + 1000))
assert np.isclose(p.sum(), 1.)
order = np.argsort(-p)
k = np.searchsorted(np.cumsum(p[order]), .9) + 1
allowed = order[:k]
p_allowed = p[allowed] / p[allowed].sum()
samples = rng.choice(allowed, size=10000, p=p_allowed)
print(np.bincount(samples, minlength=len(z)) / len(samples))
```

扩展 Top-k、Temperature、确定性平局和非法候选检测。固定种子有助于复现，但不保证跨硬件或跨版本完全确定。使用合理的采样误差容限，将实测频率与理论概率比较。

## 工程实践

解码选择下一个 token 时，只需投影最后一个隐藏行；教师强制（teacher forcing）训练则计算许多位置的损失。查看 cross_entropy，并对比从 log-softmax 取目标值再取负的结果。按模式约束解码时，在抽样前遮蔽非法词表项；一个 token 片段可能包含多个语法字符。

阅读共享实现中的 `softmax`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_stability_and_preference_margin
```

## 课程总结（Summary）

LM Head 将隐藏状态映射为词表 logits。稳定 Softmax 得到概率，Log-Sum-Exp 支持交叉熵，其梯度是概率减目标。生成策略决定下一 token 的选择。Temperature、Top-k、Top-p 改变采样，Beam Search 保留部分序列，语法约束限制语法却不能保证真值或授权。

## 知识检查（Knowledge Checks）

1. 宽度 1024、词表 50,000 时，推导 LM Head 形状。
2. 证明 Softmax 对常数平移不变。
3. 对 logits [0,0,0]、目标 1，计算损失与 logits 梯度。
4. 对 [.6,.2,.15,.05] 应用 Top-k=2 和 Top-p=.8，解释阈值边界。
5. 设计测试区分非法 JSON、截断 JSON 与语法合法但操作越权的 JSON。

## 面试题

1. 训练损失为何应接收原始 logits？top-p 和温度如何相互影响？

[参考答案](Interview-Answers.CN.md#lesson-10)

## 一手参考资料

- [Weight tying](https://arxiv.org/abs/1608.05859)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [Nucleus sampling](https://arxiv.org/abs/1904.09751)
