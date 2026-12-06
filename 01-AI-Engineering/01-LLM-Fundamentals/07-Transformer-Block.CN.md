# 第 07 课 — Transformer 模块（Transformer Block）

[English](07-Transformer-Block.md) | [简体中文](07-Transformer-Block.CN.md)

[目录](README.CN.md) · [← 06](06-Multi-Head-Attention.CN.md) · [08 →](08-Positional-Encoding-RoPE.CN.md)

## 原理

解码器模块（decoder block）由归一化（normalization）、因果注意力、残差加法（residual addition）和逐位置 FFN 组成。前置归一化（pre-norm）用于各分支输入；残差保留直接的加法路径。LayerNorm 会中心化并缩放，RMSNorm 按均方根缩放而不减均值。SwiGLU 用单独投影的 SiLU 激活门控升维向量。

## 数学与手算

写作 Y=X+Attn(RMS(X))、Z=Y+FFN(RMS(Y))。若 F 为一个残差分支，x+F(x) 的雅可比矩阵（Jacobian）为 I+J_F。取 x=[3,4]、缩放参数为一、忽略 epsilon，则均方根为 √12.5，归一化结果约为 [.849,1.131]。使用列向量记号，FFN 为 D(SiLU(Gx) ⊙ Ux)；门控和升维分别输出 m 通道，降维由 m 映射到 d。

## 工程实践

比较 Block.forward 和[`LlamaDecoderLayer` 的固定版本源码](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py)。将两个残差分支置零，验证输出等于输入。改变归一化位置会改变激活统计量和检查点兼容性。残差有助于梯度传播，数值稳定性仍需单独验证。

阅读共享实现中的 `Block`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_logits_causality_and_tying
```

## 面试题

1. 前置归一化和后置归一化有什么区别？如何定位激活爆炸？

[参考答案](Interview-Answers.CN.md#lesson-07)

## 一手参考资料

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [RMSNorm](https://arxiv.org/abs/1910.07467)
- [SwiGLU](https://arxiv.org/abs/2002.05202)
