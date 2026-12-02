# 第 02 课 — 分词机制（Tokenization）

[English](02-Tokenization.md) | [简体中文](02-Tokenization.CN.md)

[目录](README.CN.md) · [← 01](01-Language-Modeling.CN.md) · [03 →](03-Embedding.CN.md)

## 原理

分词器（tokenizer）定义模型的离散样本空间，也是模型接口的一部分。字节级字节对编码（byte pair encoding，BPE）从 256 个 UTF-8 字节符号开始，贪心合并常见的相邻符号对。编码时重放学习到的合并优先级。基础字节表能覆盖有效 UTF-8 中的字符。Unicode 规范化（normalization）、预分词（pre-tokenization）、特殊 token 和对话模板（chat template）仍会显著改变 token ID。SentencePiece 还支持一元语言模型（unigram model），通过子词似然选择切分，BPE 则依据合并优先级。

## 数学与手算

对每个独立序列，累加相邻位置等于符号对 (a,b) 的指示函数，得到该对的总频数。选择频数最大的对，分配新 ID，再从左向右替换不重叠的实例。在两份 abab 中，(a,b) 出现四次，(b,a) 出现两次。合并一次后，abab 编为 [256, 256]。在 aaa 中，相邻对的计数会高于实际可替换的次数。解码时先拼接字节，再转回文本。

## 工程实践

在同一分词器下，比较留出的英文、中文和代码样本中每个 UTF-8 字节对应的 token 数，记录语料组成和规范化方式。更大的词表可能缩短序列，也会增加嵌入层（embedding）和输出投影（output projection）的规模。阅读 tiktoken 中正则切分和字节对合并的先后顺序。实验把每行当作一个独立的可合并区域。

阅读共享实现中的 `ByteBPE`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_bpe_merge_and_unicode
```

## 面试题

1. 为什么视觉相近的 prompt 可能有不同的 token 数？替换分词器后模型失效，你如何排查？

[参考答案](Interview-Answers.CN.md#lesson-02)

## 一手参考资料

- [Subword BPE paper](https://aclanthology.org/P16-1162/)
- [SentencePiece paper](https://aclanthology.org/D18-2012/)
- [tiktoken implementation](https://github.com/openai/tiktoken/blob/0.8.0/src/lib.rs)
