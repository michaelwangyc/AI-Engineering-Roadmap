# 第 06 课 — 多头注意力（Multi-Head Attention）

[English](06-Multi-Head-Attention.md) | [简体中文](06-Multi-Head-Attention.CN.md)

[目录](README.CN.md) · [← 05](05-Self-Attention.CN.md) · [07 →](07-Transformer-Block.CN.md)

## 原理

多头注意力（multi-head attention，MHA）学习不同的投影子空间，每个头独立进行 softmax。拼接各头输出，再以输出投影混合。分组查询注意力（grouped-query attention，GQA）让固定的一组查询头共享 K/V。只有一个 KV 头时称为多查询注意力（multi-query attention，MQA）；KV 头与查询头一一对应时为 MHA。

## 数学与手算

若 d=32、H_q=4、d_h=8，Q 的形状为 [B,4,T,8]。当 H_kv=2，K、V 形状均为 [B,2,T,8]，查询头 0–1 共用第 0 个 KV 头。每个 token 拼接四个宽度为 8 的向量。忽略偏置，注意力投影参数数为 2d²+2dH_kv d_h = 3072，MHA 为 4096。每层每个 token 的 KV 缓存标量数由 64 降至 32。

## 工程实践

在 LlamaAttention 中追踪 reshape、头维度转置、KV 分组和输出展平。实验存储紧凑 KV，但调用 SDPA 时会复制 KV，可能分配中间张量。实际吞吐量受内核及共享 KV 的复用效率影响。可以给每个头放入不同的哨兵值来检查拆分和拼接。

阅读共享实现中的 `Attention`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## 面试题

1. GQA 如何减少推理内存？它会减少注意力权重的行数吗？

[参考答案](Interview-Answers.CN.md#lesson-06)

## 一手参考资料

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [Grouped-query attention](https://arxiv.org/abs/2305.13245)
- [Llama attention source](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py)
