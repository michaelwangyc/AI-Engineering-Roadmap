# 第 04 课 — 神经网络与前向传播（Neural Networks & Forward Propagation）

[English](04-Neural-Networks.md) | [简体中文](04-Neural-Networks.CN.md)

[目录](README.CN.md) · [← 03](03-Embedding.CN.md) · [05 →](05-Self-Attention.CN.md)

## 原理

线性层（linear layer）对每个 token 应用同一仿射映射（affine map）。前馈网络（feed-forward network，FFN）由升维、逐元素非线性和降维组成。它在每个 token 内混合通道，注意力则跨 token 传递信息。训练保留反向传播需要的中间结果，推理可以关闭梯度跟踪。

## 数学与手算

设 X:[B,T,d]、U:[d,m]、b:[m]、D:[m,d_out]。计算 A=XU+b、R=max(A,0)、Y=RD。取 X=[2,-1]、U=I、b=[-1,0]、D 为 [3,2] 的转置，隐藏行是 [1,0]，Y=3。若上游梯度为 1，则 dL/dD 为 [1,0] 的转置，dL/dA=[3,0]，因为未激活通道的 ReLU 导数为零。移除激活函数后，两个仿射变换可以合并成一个。

## 工程实践

PyTorch Linear 以 [out,in] 存储权重，计算时乘其转置。追踪维度，并微扰一个激活通道的权重，用有限差分（finite differences）验证梯度。增大 FFN 宽度会增加激活内存和矩阵乘法开销。比较时固定批量、序列长度和数据类型。

阅读共享实现中的 `mlp`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_embedding_and_mlp
```

## 面试题

1. FFN 为什么需要激活函数？矩阵恰好为方阵时，你如何发现误用转置？

[参考答案](Interview-Answers.CN.md#lesson-04)

## 一手参考资料

- [Backpropagation paper](https://doi.org/10.1038/323533a0)
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
