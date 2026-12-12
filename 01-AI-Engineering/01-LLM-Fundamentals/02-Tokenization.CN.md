# 第 02 课 — 分词机制（Tokenization）

[English](02-Tokenization.md) | [简体中文](02-Tokenization.CN.md)

[目录](README.CN.md) · [← 01](01-Language-Modeling.CN.md) · [03 →](03-Embedding.CN.md)

## 概览（Overview）

第一课用空白切分文本，本课构建能编码多语言文本、并从语料学习常见多字节片段的分词器。需要理解 Python 列表与字典，以及文本和底层字节之间的区别。UTF-8 使用一到四个字节表示一个 Unicode 码点。例如 `a` 对应字节 97，`中` 对应三个十六进制字节 `E4 B8 AD`。

## 为什么要学（Motivation）

训练和部署使用不同的分词器时，同一个输入 ID 可能查到无关的 embedding 行。即使两个词表大小相同也有可能错配。分词还影响上下文长度与成本。同一份文本可能在一种分词器下符合预算，在另一种分词器下超出 token 上限。

## 学习目标（Learning Objectives）

- 跟踪 Unicode 文本到字节、token ID，再回到文本的过程。
- 手算两轮 BPE 合并，并在新输入上重放合并规则。
- 排查分词配置错配，解释词表大小和序列长度的权衡。

## 课程提纲（Lesson Outline）

1. **原理**定义基础字节词表，区分学习规则与使用规则。
2. **数学与手算**展示如何用计数和改写顺序构建具体词表。
3. **工程实践与综合示例**用 Python 复现手算，并联系生产分词的行为。

## 详细课程（Detailed Lesson）：从文字到模型输入

### 1. 文字不是张量

神经网络无法直接把字符串 coffee 与权重矩阵相乘，因此首先需要把文字表示成一串有限的离散符号。Unicode 码点（code point）标识字符，UTF-8 将码点编码为字节（byte）。词元（token）则是特定分词器定义的单位，不一定等于字符、字节或单词。例如 `中a` 有两个码点、四个 UTF-8 字节：[228,184,173,97]。即便训练语料从未出现过“中”，字节级分词器也能表示它。Token ID 是索引，不是语义大小的数值。

### 2. 为什么不直接用空格分词？

假设语料有 play、played、playing。单词级分词（word-level tokenization）需要分别保存三个词，新词 playful 可能变成未知词。字符级分词（character-level tokenization）可以表示新词，却需要七个 token 表示 playing。子词分词（subword tokenization）可能将其分成 [play,ing]，让不同单词共享片段。并不存在唯一正确的切分；目标是在词表大小、序列长度、覆盖率和训练效果之间取得平衡。没有空格作为词边界的语言尤其难以用空格切分。

| 策略 | playing 的示意切分 | 权衡 |
| --- | --- | --- |
| 单词级 | [playing] | 序列短，但词表大且有未知词 |
| 字符级 | [p,l,a,y,i,n,g] | 词表小，但序列长 |
| 子词级 | [play,ing] | 复用片段，切分依赖学习到的词表 |
| 字节级 | UTF-8 字节，可进一步合并 | 覆盖广，罕见文本可能占很多 token |

### 3. 手工训练 BPE

使用玩具语料 ["low","low","lower","new"]，为了便于理解先用字符而非字节。第一轮统计 (l,o):3、(o,w):3、(w,e):1、(e,r):1、(n,e):1、(e,w):1。平局时选择 (l,o)，全部替换成 lo，得到 ["lo w","lo w","lo w e r","n e w"]。重新统计后 (lo,w):3 最大，将其合并为 low，得到 ["low","low","low e r","n e w"]。如果基础词表含有 s 和 t，那么只使用这两条规则，lowest 编码为 ["low","e","s","t"]；字节级 BPE 的基础字节必然包含这两个字母。关键是：编码新输入时不会重新统计并训练，而是复用训练阶段学习到的合并顺序。

真实字节级版本使用 256 个基础字节符号。每次合并为一对 ID 分配一个新 ID。若成功合并 100 次，不计特殊 token，词表就有 356 项。保存分词器时不仅要保存词表，还要保存合并优先级及预处理配置。

### 4. BPE、WordPiece、Unigram 与 SentencePiece

BPE 贪心学习频繁相邻符号的合并规则。WordPiece 通常在推理时使用最长匹配优先（longest-match-first），词表常带有 ## 等续接标记；训练准则不是简单照搬 BPE 的原始频次，具体训练配方可能不同。假设词表含 play、##ing、##er，playing 就可切成 [play,##ing]。若无法完整切分，可能产生未知 token。

一元语言模型（unigram language model）先建立候选片段集合，为各片段分配概率，再选择概率乘积最大的切分（等价于最小化负对数概率之和）。假设 abc 的两种切分 [ab,c] 和 [a,bc] 的概率分别为 $`0.3\times0.2=0.06`$、$`0.1\times0.4=0.04`$，前一种更优。训练中逐渐裁剪片段并尽量保留似然。SentencePiece 是支持 BPE 和 Unigram 的工具包，可直接处理原始句子并显式表示空白，并非另一种 BPE 的同义词。

### 5. 特殊 Token、对话模板与部署

BOS 可标记开始，EOS 可标记终止，padding 用于构造规则批次，角色分隔符标明消息角色。这些由模型定义，不是统一约定。对话模板（chat template）会将角色和消息序列化成实际 token 流，因此视觉上相同的 prompt 可能得到不同 ID。模板已经添加 BOS 时，不应手动再添加。停止字符串和 EOS ID 也是不同的停止条件。

例如服务上下文上限 8192，预留输出 512 token，输入预算为 7680。序列化后 7600 token 的输入能放进去，7800 则不能。应统计系统消息、模板、工具定义与检索文档，而非只看用户文字。按字符数截断既可能破坏预算也可能破坏语义。部署时将分词器版本与模型检查点绑定，检查已知样例的编码 ID，并对代表性文本进行往返测试。规范化（normalization）可能改变原文本，单个字节 token 也可能无法独立解码。

### 6. 学习实践

用 Counter 实现一次相邻对统计，与 ByteBPE 对照。解释相邻重叠对为何不能重复替换。测试未见过的 Unicode 文本、空白、空字符串和 emoji。用同一个分词器比较英文、中文和代码样本，记录字符数、字节数、token 数与配置，而不是根据一个句子就下结论。区分玩具语料训练的分词器与生产系统所需的多样化语料。


## 原理

分词器（tokenizer）定义模型的离散样本空间，也是模型接口的一部分。字节级字节对编码（byte pair encoding，BPE）从 256 个 UTF-8 字节符号开始，贪心合并常见的相邻符号对。编码时重放学习到的合并优先级。基础字节表能覆盖有效 UTF-8 中的字符。Unicode 规范化（normalization）、预分词（pre-tokenization）、特殊 token 和对话模板（chat template）仍会显著改变 token ID。SentencePiece 还支持一元语言模型（unigram model），通过子词似然选择切分，BPE 则依据合并优先级。

## 数学与手算

设语料含 $`N`$ 个独立序列，第 $`n`$ 个序列的长度为 $`T_n`$。相邻符号对 $`(a,b)`$ 的频次为：

```math
C(a,b)=\sum_{n=1}^{N}\sum_{i=1}^{T_n-1}\mathbf{1}\!\left[s_i^{(n)}=a,\ s_{i+1}^{(n)}=b\right]
```

指示函数在条件成立时为 1，否则为 0。每轮选择频数最高的符号对，平局按固定规则处理：

```math
(a^*,b^*)\in\operatorname*{arg\,max}_{(a,b):\,C(a,b)>0} C(a,b)
```

没有相邻对时停止。成功合并 $`M`$ 次后，字节级 BPE 的词表大小（不计特殊 token）为：

```math
|\mathcal V|=256+M,\qquad M=100\implies|\mathcal V|=356
```

两份 abab 的初始频次为：

```math
\begin{aligned}C(a,b)&=2+2=4,\\ C(b,a)&=1+1=2.\end{aligned}
```

Unigram 模型则给每个片段 $`u`$ 分配概率 $`p(u)`$。令 $`\mathcal S(x)`$ 为文本 $`x`$ 的有效切分集合，选择使概率乘积最大（等价于负对数和最小）的切分：

```math
\begin{aligned}s^*&=\operatorname*{arg\,max}_{s=(u_1,\ldots,u_k)\in\mathcal S(x)}\prod_{i=1}^{k}p(u_i)\\&=\operatorname*{arg\,min}_{s=(u_1,\ldots,u_k)\in\mathcal S(x)}-\sum_{i=1}^{k}\ln p(u_i).\end{aligned}
```



```math
\begin{aligned}P([ab,c])&=0.3\times0.2=0.06,\\P([a,bc])&=0.1\times0.4=0.04.\end{aligned}
```

第一种切分更优。对于上下文预算，令 $`C`$ 为总容量，$`R`$ 为预留生成长度，$`T`$ 为序列化后的输入 token 数：

```math
T+R\le C,\qquad T\le8192-512=7680
```



对每个独立序列，累加相邻位置等于符号对 (a,b) 的指示函数，得到该对的总频数。选择频数最大的对，分配新 ID，再从左向右替换不重叠的实例。在两份 abab 中，(a,b) 出现四次，(b,a) 出现两次。合并一次后，abab 编为 [256, 256]。在 aaa 中，相邻对的计数会高于实际可替换的次数。解码时先拼接字节，再转回文本。

从字节 ID `a=97`、`b=98` 出发，两份 `abab` 让训练首先把 `(97,98)` 合并为 256。每个训练序列现在都是 `[256,256]`。重新计数后，`(256,256)` 出现两次，所以第二个合并 ID 257 代表字节串 `abab`。实验遇到频数相同的对时，按整数 ID 元组排序。编码时固定规则并按训练顺序重放。对于没见过的 `ababab`：

| 步骤 | 表示 |
| --- | --- |
| UTF-8 字节 ID | `[97,98,97,98,97,98]` |
| 应用合并 256 | `[256,256,256]` |
| 从左到右应用合并 257 | `[257,256]` |
| 拼接 ID 257 和 256 对应的字节串 | `b'ababab'` |
| 解码完整字节串 | `ababab` |

即使某个 token 在多字节字符中间结束，这个流程仍然可行。先把完整字节流拼好，再做 UTF-8 解码。模型看到的 token ID 指向词表项，每个词表项可以包含多个字节。

## 工程实践

在同一分词器下，比较留出的英文、中文和代码样本中每个 UTF-8 字节对应的 token 数，记录语料组成和规范化方式。更大的词表可能缩短序列，也会增加嵌入层（embedding）和输出投影（output projection）的规模。阅读 tiktoken 中正则切分和字节对合并的先后顺序。实验把每行当作一个独立的可合并区域。

阅读共享实现中的 `ByteBPE`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_bpe_merge_and_unicode
```

## 综合示例（Integrated Example）

在章节目录下安装[实验依赖](13-Implementation-Experiments.CN.md)，再运行以下代码。

```python
from fundamentals import ByteBPE

tokenizer = ByteBPE(["abab", "abab"], num_merges=2)
assert tokenizer.encode("ababab") == [257, 256]
assert tokenizer.encode("中") == [228, 184, 173]
assert tokenizer.decode(tokenizer.encode("中ababab")) == "中ababab"
print(tokenizer.encode("中ababab"))  # [228, 184, 173, 257, 256]
```

合并语料只含 ASCII，但基础字节词表仍覆盖 `中`。混合字符串用了五个 token，其中两个来自学到的合并。把合并次数改成一轮，比较序列长度和词表大小。排查生产错配时，给两个分词器同一段文本，逐步比较 UTF-8 字节、预分词、词表和合并配置、对话模板与特殊 token 设置，记录最早出现差异的位置。为便于跟踪，本实验省略生产预处理选项，每条合并规则扫描一次字符串。

## 课程总结（Final Summary）

基础字节提供未知文本的兜底表示。训练发现频繁的相邻对，编码按顺序重放学到的规则。最终词表和预处理配置共同构成模型接口。第 03 课会用这些 ID 索引 embedding 行。

## 知识自测（Knowledge Checks）

1. 语料不变时，只合并一轮，`ababab` 的 ID 是什么？**核对：** `[256,256,256]`。
2. 为什么 `aaa` 有两个相邻 `aa`，同一轮却只能替换一次？**核对：** 两对共享中间的字节，第一次替换用掉了它。

## 面试题

1. 为什么视觉相近的 prompt 可能有不同的 token 数？替换分词器后模型失效，你如何排查？

[参考答案](Interview-Answers.CN.md#lesson-02)

## 一手参考资料

- [Subword BPE paper](https://aclanthology.org/P16-1162/)
- [SentencePiece paper](https://aclanthology.org/D18-2012/)
- [tiktoken implementation](https://github.com/openai/tiktoken/blob/0.8.0/src/lib.rs)
