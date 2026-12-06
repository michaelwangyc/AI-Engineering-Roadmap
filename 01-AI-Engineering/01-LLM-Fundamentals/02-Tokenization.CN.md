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

## 原理

分词器（tokenizer）定义模型的离散样本空间，也是模型接口的一部分。字节级字节对编码（byte pair encoding，BPE）从 256 个 UTF-8 字节符号开始，贪心合并常见的相邻符号对。编码时重放学习到的合并优先级。基础字节表能覆盖有效 UTF-8 中的字符。Unicode 规范化（normalization）、预分词（pre-tokenization）、特殊 token 和对话模板（chat template）仍会显著改变 token ID。SentencePiece 还支持一元语言模型（unigram model），通过子词似然选择切分，BPE 则依据合并优先级。

## 数学与手算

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
