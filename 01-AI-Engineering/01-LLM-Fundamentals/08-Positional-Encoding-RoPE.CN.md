# 第 08 课 — 位置编码与 RoPE（Positional Encoding & RoPE）

[English](08-Positional-Encoding-RoPE.md) | [简体中文](08-Positional-Encoding-RoPE.CN.md)

[目录](README.CN.md) · [← 07](07-Transformer-Block.CN.md) · [09 →](09-Modern-LLM-Architecture.CN.md)

## 原理

可将学习的绝对位置向量或正弦位置向量加到输入上。因果掩码通过可见范围施加顺序。旋转位置嵌入（rotary position embedding，RoPE）进一步旋转投影后的 Q 和 K，让匹配分数显式依赖相对位置，V 保持原样。每对通道使用一个频率，常见形式为 base 的 −2j/d_h 次幂。

## 数学与手算

旋转矩阵 R(pω) 的正交性给出 R(pω)ᵀR(qω)=R((q−p)ω)。内容向量固定时，旋转后内积依赖 q−p。若两个内容向量均为 [1,0]，ω=π/2、p=2、q=3，位置差一步，内积为零；q=4 时内积为 −1。旋转保持范数。

## 工程实践

实验配对相邻通道，固定版本 Llama 源码则对半配对；更改配对约定需要兼容的投影权重。缓存中的键已经旋转，因此新键和查询必须用带偏移的绝对位置旋转。增大配置窗口仍可能降低质量；应用 RoPE 缩放后，应按位置和长度分层评估准确性。

阅读共享实现中的 `rope`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_rope_relative_position
```

## 面试题

1. 为何 RoPE 能编码相对位置？为何预填充正常而增量解码失效？

[参考答案](Interview-Answers.CN.md#lesson-08)

## 一手参考资料

- [Transformer sinusoidal positions](https://arxiv.org/abs/1706.03762)
- [RoFormer](https://arxiv.org/abs/2104.09864)
- [Position interpolation](https://arxiv.org/abs/2306.15595)
