# 第 10 课 — 语言模型输出层与 Softmax（LM Head & Softmax）

[English](10-LM-Head-Softmax.md) | [简体中文](10-LM-Head-Softmax.CN.md)

[目录](README.CN.md) · [← 09](09-Modern-LLM-Architecture.CN.md) · [11 →](11-Training-Alignment.CN.md)

## 原理

语言模型输出层（LM head）将隐藏行映射到词表 logits。logits 是未归一化分数。计算 softmax 时先减去行最大值，避免指数溢出。交叉熵（cross-entropy）接收 logits，并在内部计算稳定的 log-softmax。贪心解码（greedy decoding）选 argmax；温度（temperature）用正数除 logits；top-k 限制候选数；top-p 保留累计概率首次达到阈值的排序前缀，再归一化。

## 数学与手算

若 H:[B,T,d]、W:[V,d]，则 Z=HWᵀ:[B,T,V]。对 logits [1000,1000,999] 减 1000 得 [0,0,−1]，概率约为 [.4223,.4223,.1554]。若目标是第三个 token，损失为 1+log(2+e⁻¹)≈1.862。log-sum-exp 的导数为 softmax，所以交叉熵对 logits 的梯度为 p−one_hot(target)。当 top-p=.8，前两个 token 保留并归一化为 [.5,.5]。

## 工程实践

解码选择下一个 token 时，只需投影最后一个隐藏行；教师强制（teacher forcing）训练则计算许多位置的损失。查看 cross_entropy，并对比从 log-softmax 取目标值再取负的结果。按模式约束解码时，在抽样前遮蔽非法词表项；一个 token 片段可能包含多个语法字符。

阅读共享实现中的 `softmax`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_stability_and_preference_margin
```

## 面试题

1. 训练损失为何应接收原始 logits？top-p 和温度如何相互影响？

[参考答案](Interview-Answers.CN.md#lesson-10)

## 一手参考资料

- [Weight tying](https://arxiv.org/abs/1608.05859)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [Nucleus sampling](https://arxiv.org/abs/1904.09751)
