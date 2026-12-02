# 第 01 课 — 语言建模与大语言模型基础（Language Modeling & LLM Fundamentals）

[English](01-Language-Modeling.md) · [章节目录](README.md) · [路线图](../../ROADMAP.md)

学完本课后，你应能为一段续写计算概率，解释下一词元训练（next-token training）与生成（generation）的区别，并实现一个基线模型（baseline），用实际输出来验证这些概念。

## 从文本到预测

语言模型（language model）为词元序列分配概率。分词器（tokenizer）把文本拆成词元（token），再将每个词元映射到有限词表（vocabulary）中的整数 ID。一个词元可以是一个词、一个片段、一个字节或一个特殊标记。下面的例子以空格分隔的单词作为词元，并用 `<BOS>` 和 `<EOS>` 分别标记序列的开始和结束。

GPT 风格的因果大语言模型（causal LLM）是一种大型神经语言模型。它学习到的权重（weights）是不同输入共用的数值参数。一次前向传播（forward pass）将前缀（prefix）的词元 ID 映射为下一个词元的概率分布。每一步都以当前上下文窗口（context window）中可用的词元为条件。同一段文本可以有多种合理的续写，加入新词元后，各种续写的可能性也会改变。

~~~mermaid
flowchart LR
    A["文本"] --> B["分词器"]
    B --> C["前缀词元 ID"]
    C --> D["模型前向传播"]
    D --> E["词表 logits"]
    E --> F["概率"]
    F --> G["选择一个词元"]
    G -->|追加并重复| C
~~~

## 为序列计算概率

回顾 $`P(a,b)=P(a)P(b\mid a)`$，竖线表示“给定”。反复应用这个等式就得到概率链式法则（chain rule）。设 $`x_1,\ldots,x_T`$ 是隐含的序列开始标记之后的词元，则有

```math
p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{\lt t}).
```

其中 $`\theta`$ 表示模型参数。对词表中所有候选词元求和，每一步的条件概率分布之和都为 1。为提示（prompt）之后的续写计算概率时，仍用同样的乘积，从第一个新增词元开始，并以完整提示作为初始前缀。如果要为明确在某处结束的序列计算概率，应把结束标记也计入。

假设一个简化模型收到 `i like`，为 `tea` 分配概率 $`2/3`$，为 `coffee` 分配概率 $`1/3`$。看到 `i like tea` 后，它为 `<EOS>` 分配概率 $`5/8`$。在给定提示的条件下，特定续写 `tea <EOS>` 的概率为 $`(2/3)(5/8)=5/12`$。再乘以提示本身的概率，就得到从序列起点开始计算的完整拼接序列概率。如果两步都使用同一分布，就会忽略新增词元对下一步的影响。

## 从 logits 到概率

给定一个前缀，神经模型会为词表中的每一项输出一个分数 $`z_i`$，称为 logit（归一化前的分数，复数为 logits）。Softmax 对这些分数取指数并归一化，使所得概率之和为 1。

```math
p_i=\frac{\exp(z_i-m)}{\sum_j\exp(z_j-m)},\qquad m=\max_j z_j.
```

公共因子 $`\exp(-m)`$ 会在分子和分母中约掉。减去最大值后，每个指数项都不超过 1，从而避免较大的正 logit 造成数值溢出（overflow）。对于分数 $`[\ln 2,0,0]`$，相对权重为 $`[2,1,1]`$，因此概率是 $`[0.5,0.25,0.25]`$。

对应到模型架构，设单条序列有 $`T`$ 个输入词元，隐藏维度（hidden width）为 $`d`$，词表大小为 $`V`$。嵌入（embedding）将 ID 转成向量。因果 Transformer 层融合允许访问的位置上的信息，输出隐藏状态矩阵（hidden-state matrix）$`H\in\mathbb{R}^{T\times d}`$。输出投影（output projection）$`W\in\mathbb{R}^{d\times V}`$ 给出 logits $`Z=HW\in\mathbb{R}^{T\times V}`$，此处省略可能存在的偏置（bias）。第 $`t`$ 行为输入位置 $`t`$ **之后**的词元候选打分。Softmax 沿词表维度对每一行分别归一化。

## 训练与生成

在下一词元训练中，文本本身提供标签（label）。对于 `<BOS> i like tea <EOS>`，输入是 `<BOS> i like tea`，目标（target）是 `i like tea <EOS>`。基于 `<BOS> i like` 计算的那一行以 `tea` 为目标来计分。因果掩码（causal mask）阻止该行读取 `tea` 或更靠后的词元作为输入。由于训练时所有真实前缀都已知，Transformer 可以并行计算这些行。每次预测都使用观测到的真实前缀，这种做法称为**教师强制（teacher forcing）**。

乘积的对数等于对数之和，因此序列对数似然（sequence log-likelihood）等于观测词元的对数概率（log-probability）之和。最大化似然等价于最小化负对数似然。对 $`N`$ 个参与计分的词元，平均负对数似然（mean negative log-likelihood）为

```math
L=-\frac{1}{N}\sum_{t=1}^{N}\ln p_\theta(x_t\mid x_{\lt t}).
```

当目标采用独热编码（one-hot encoding）时，每一行的交叉熵（cross-entropy）恰好等于目标词元的负对数概率。训练通过更新权重来降低平均损失（loss）。当序列长度不同时，实际评估应把所有参与计分的词元汇总求平均。先对各序列求均值再等权平均会改变词元的权重。填充（padding）既不应计入损失，也不应计入参与计分的词元数量。

前面例子中，`tea <EOS>` 的两个负对数概率约为 $`0.4055`$ 和 $`0.4700`$ 纳特（nat），平均损失为 $`0.4377`$。困惑度（perplexity）等于 $`\exp(L)`$，约为 $`1.5492`$。它是模型分配给目标词元的概率的几何平均数的倒数。若 $`V`$ 个词元服从均匀分布，困惑度就是 $`V`$。比较词元级困惑度时，应使用相同的分词方式、评估数据和计分规则。

生成时，用前缀的最后一行选择一个词元，将它追加到前缀，再重复此过程，直到满足结束条件，例如生成 EOS 或达到词元数上限。生成期间权重保持固定。贪心解码（greedy decoding）选择概率最大的词元，采样（sampling）则按概率分布抽取词元。例如，第一条分支的概率为 $`0.6`$，其最佳结尾的条件概率为 $`0.5`$，则该分支的最佳完整路径概率是 $`0.30`$。另一条分支的概率为 $`0.4`$，结尾的条件概率为 $`0.9`$，完整路径概率就是 $`0.36`$。第一步概率最大的选择可能产生概率更低的完整序列。生成时，前面任何一次不理想的选择都会成为下一步前缀的一部分。

## 实验 — 训练二元语法基线（bigram baseline）

在本课目录下，使用 Python 3.10 或更高版本运行 [bigram.py](bigram.py) 和配套的[单元测试](test_bigram.py)。

~~~sh
python3 bigram.py
python3 -m unittest -v test_bigram
~~~

该基线只使用前缀的最后一个词元来估计分布。设 $`C(u,v)`$ 统计观测到的转移次数，$`V`$ 是可能的下一词元数量（包含 EOS，排除 BOS），加 $`\alpha`$ 平滑（add-$`\alpha`$ smoothing）的公式为

```math
p(v\mid u)=\frac{C(u,v)+\alpha}{\sum_w C(u,w)+\alpha V}.
```

语料（corpus）包含两次 `i like tea` 和一次 `i like coffee`。当 $`\alpha=1`$ 时，`like → tea` 出现 2 次，`like` 后的转移总次数为 3，且 $`V=5`$。由此得到的概率是 $`3/8`$。`tea → <EOS>` 的概率是 $`3/7`$。这些值与理论部分手动设定的概率不同。脚本在给定 `i like` 时为同一段两词元续写计分，并从该提示出发进行贪心生成。最大概率并列时，按词表顺序选择。

计数表适合常见的相邻词元对，也便于检查。固定的上下文长度可能把不同意图合并到同一分布中，而罕见转移的概率对平滑参数较敏感。因果神经语言模型可以利用更长的上下文，并通过学习到的表示（learned representations）在不同样本之间共享统计信息。它需要更多计算，也更难把单次预测追溯到具体样本。

1. 凭记忆实现平滑公式。验证每一行的概率之和为 1，并验证词表里从未在该前缀后出现的词元仍有正概率。
2. 手算基线对 `tea <EOS>` 的续写概率和困惑度，再与脚本输出对照。把 $`\alpha`$ 改成 $`0.1`$，解释未见转移的概率以及 `like` 后最有把握的预测会怎样变化。
3. 用 `i like tea` 和 `you like coffee` 训练。比较 `i like` 和 `you like` 后的分布，解释两者为何相同。设计一个使用最后两个词元的基线，并举出一个会产生数据稀疏（sparsity）问题的情形。
4. 添加一个接收带种子随机数生成器（seeded random generator）的采样解码器。测试生成序列是否在遇到 EOS 或达到词元上限时停止。比较完整生成序列之前，先固定一个前缀，观察多次抽样的结果。

## 面试题

1. **自回归大语言模型（autoregressive LLM）预测什么？** 它预测给定可用前缀时下一个词元 ID 的条件分布。依次相乘各步的条件概率可得到序列概率。解码负责选择实际输出的续写。
2. **为什么目标要错开一个位置？** 每一行应预测输入前缀之后的词元。如果目标没有错开，模型可能因复制已看到的词元而得到更低的损失。无论是对标签做右移（right shift），还是分别对 logits 和标签做切片（slicing），都要验证两者按预期对齐。
3. **训练损失低得异常时，如何调试？** 检查带位置索引的一组输入与目标，并核对参与计分的词元数量。在评估模式（evaluation mode）下关闭 dropout（随机失活），修改严格位于选定行之后的一个词元，确认该行的 logits 在数值容差（numerical tolerance）内保持不变。如果 logits 发生变化，说明未来位置的信息可能传到了这一行。
4. **为什么长序列使用对数概率？** 大量很小的数相乘可能发生下溢（underflow）。对数概率可以相加，也便于把误差分解到各个词元。
5. **为什么表述流畅的事实错误也可能获得高概率？** 训练目标鼓励模型给学习到的分布中更可能出现的续写分配更高概率。下一词元概率衡量的是在该模型和前缀下续写有多合理。核实事实还需要关于该说法的证据。

## 结课自测

合上教材，把一段含两个词元的续写概率分解为条件概率的乘积，算出平均损失，再用一个新的三词例子解释输入与目标如何错开。运行实验测试，并解释为什么以同一个词结尾的两个前缀会得到相同的基线预测。对未掌握的项目换一个例子再做一遍，然后再进入第 02 课，了解分词器如何选择模型要预测的单位。后续课程还会推导注意力（attention）、分析语言模型输出头（LM head），并进一步讨论训练和解码。

## 一手参考资料

- Bengio 等（2003），[A Neural Probabilistic Language Model](https://jmlr.org/papers/v3/bengio03a.html)。阅读引言，了解序列概率、n 元语法（n-grams）和共享表示（shared representations）。
- Radford 等（2018），[Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)。第 3.1 节描述从左到右的训练目标（left-to-right objective）和输出分布（output distribution）。
- Vaswani 等（2017），[Attention Is All You Need](https://arxiv.org/abs/1706.03762)。第 3.1 节和第 3.4 节描述原始编码器—解码器 Transformer（encoder-decoder Transformer）中的因果掩码，以及如何把隐藏状态投影为词表分数。
