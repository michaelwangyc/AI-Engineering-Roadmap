# 06 · 泛化、偏差与方差

[English](06-Generalization-Bias-and-Variance.md) · [简体中文](06-Generalization-Bias-and-Variance.CN.md) · [目录](README.CN.md) · [← 监督与无监督学习](05-Supervised-and-Unsupervised-Learning.CN.md) · [损失函数 →](07-Loss-Functions.CN.md)

## 问题与先修

针对不同训练集，拟合预测器是随机的。在固定输入处围绕平均预测展开平方误差；相对均值的偏离之和为零，交叉项随之消失。独立零均值结果噪声另贡献不可约方差。

先修阅读 · [监督与无监督学习](05-Supervised-and-Unsupervised-Learning.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：预测为 [1,5]、真值为 3，估计两项贡献。低偏差能否与较差预测共存？

## 推导与手算实例

把预测误差分解为预测相对模型均值的偏差，以及均值相对真值的偏差。平方产生两个平方项和两倍乘积项。乘积第二因子跨训练集为常数，第一因子的期望为零。该分解针对同一输入上的反复拟合，不能把不同难度输入的差异当成模型方差。

两个等可能模型预测 2 和 4，真实条件均值为 4。预测均值为 3，偏差平方为 1，方差为 1，直接计算平均平方误差为 2。

```math
\mathbb E[(\hat f-f)^2]=(\mathbb E[\hat f]-f)^2+\mathrm{Var}(\hat f)
```

```math
\bar f=3,\quad (3-4)^2=1,\quad [(2-3)^2+(4-3)^2]/2=1
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import statistics

def bias_variance(predictions, truth):
    return (statistics.mean(predictions)-truth)**2 + statistics.pvariance(predictions)

print(bias_variance([2,4],4))
```

## 对照实验与工程含义

把两个预测器都设为 3。偏差不变，方差消失。这揭示了误差相关性不完全时集成可能带来收益的机制。

```python
print(bias_variance([3,3],4))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_bias_variance_baseline test_examples.WorkedExamples.test_bias_variance_intervention
```

## 英文面试与独立检查

**独立练习。** 预测为 [1,5]、真值为 3，估计两项贡献。低偏差能否与较差预测共存？

What does repeated training on one fixed dataset measure?

固定同一数据集反复训练测到什么？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-06)

[一手资料](https://scikit-learn.org/stable/auto_examples/ensemble/plot_bias_variance.html)
