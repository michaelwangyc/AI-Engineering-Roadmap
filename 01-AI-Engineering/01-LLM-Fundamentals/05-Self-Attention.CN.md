# 第 05 课 — 自注意力与 QKV（Self-Attention & QKV）

[English](05-Self-Attention.md) | [简体中文](05-Self-Attention.CN.md)

[目录](README.CN.md) · [← 04](04-Neural-Networks.CN.md) · [06 →](06-Multi-Head-Attention.CN.md)

## 原理

自注意力（self-attention）将同一输入投影为查询（query，Q）、键（key，K）和值（value，V）。查询描述该行需要匹配什么，键决定匹配分数，值承载被聚合的内容。解码器的因果约束（causality）允许位置 i 看见自身及更早的位置 j。在 softmax 前遮蔽 logits。使用 padding 或自定义掩码时，要定义整行无可见键的行为；NumPy 实验假定每个查询至少能看到自身。

## 数学与手算

令 Q、K 的形状均为 [T,d_h]，则分数 QKᵀ / √d_h 的形状为 [T,T]。假设分量独立、均值为零、方差为一，点积的方差是 d_h，因此缩放后方差约为一。若 Q=K=I₂，V=[[2,0],[0,4]]，第 0 行只看自己并输出 [2,0]。第 1 行分数为 [0,1/√2]，权重约为 [.330,.670]，输出约为 [.660,2.679]。

## 工程实践

朴素分数计算和加权求和的复杂度为 O(T²d_h)，每个头显式保存分数需要 O(T²) 空间。阅读 SDPA 掩码约定：布尔值 True 表示允许参与。扰动未来 token 并与 NumPy 实现比较。长序列可用融合分块内核（fused tiled kernel）避免保存整个分数矩阵，同时保留稠密注意力。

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

## 面试题

1. 为什么除以头维度的平方根？如何用测试区分方向反了的因果掩码和维度错误？

[参考答案](Interview-Answers.CN.md#lesson-05)

## 一手参考资料

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
