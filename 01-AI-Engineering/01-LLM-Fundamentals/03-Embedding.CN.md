# 第 03 课 — 嵌入向量（Embedding）

[English](03-Embedding.md) | [简体中文](03-Embedding.CN.md)

[目录](README.CN.md) · [← 02](02-Tokenization.CN.md) · [04 →](04-Neural-Networks.CN.md)

## 原理

token ID 是地址。学习得到的嵌入（embedding）把地址映射到特征向量；上下文隐藏状态（contextual hidden states）由后续注意力和非线性变换形成。输入表 E 的形状是 [V,d]，其中 V 为词表大小，d 为模型宽度。形状 [B,T] 的 ID 变成 [B,T,d]。同一 ID 多次出现时，在位置和上下文计算前均查到同一行。

## 数学与手算

对独热行向量（one-hot row）e_i，有 e_i E = E[i]。若 E=[[1,2],[-1,3],[0,4]]，ID [2,0] 得到 [[0,4],[1,2]]。查表（gather）反向传播时把每个梯度散射（scatter）回对应行，重复 ID 的梯度相加。若 ID 2 收到 [1,0] 和 [2,3]，其输入表梯度为 [3,3]。若共享输出权重（weight tying），该行也接收输出投影的梯度。

## 工程实践

查看 torch.nn.Embedding 和实验中的 TinyLM.head.weight。共享权重节省 Vd 个权重及对应优化器状态，但仍需计算词表投影。100,000 乘 4096 的表以每元素两字节存储，约为 781 MiB。对 token 行向量取均值并不能保证检索质量。语义检索应采用为该目标训练并评估过的模型。

阅读共享实现中的 `embedding`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_embedding_and_mlp
```

## 面试题

1. 嵌入查表与矩阵乘法有何关系？输入、输出表共享时有什么变化？

[参考答案](Interview-Answers.CN.md#lesson-03)

## 一手参考资料

- [Neural probabilistic LM](https://jmlr.org/papers/v3/bengio03a.html)
- [Weight tying](https://arxiv.org/abs/1608.05859)
- [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
