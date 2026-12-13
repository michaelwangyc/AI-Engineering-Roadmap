# 07 · 损失函数

[English](07-Loss-Functions.md) · [简体中文](07-Loss-Functions.CN.md) · [目录](README.CN.md) · [← 泛化、偏差与方差](06-Generalization-Bias-and-Variance.CN.md) · [优化与梯度下降 →](08-Optimization-and-Gradient-Descent.CN.md)

## 问题与先修

损失函数（loss function）决定优化会学到哪种预测。平方损失赋予大残差较高影响；绝对损失斜率有界，最优常数为中位数。选择取决于高估与低估的业务代价。

先修阅读 · [泛化、偏差与方差](06-Generalization-Bias-and-Variance.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：对 [0,9]，哪些常数最小化绝对损失？最优解唯一吗？

## 推导与手算实例

在避开观测点处，绝对损失导数等于估计值下方样本数减上方样本数。向样本较多的一侧移动会降低损失。在中位数处次梯度包含零。这个依据数量平衡的条件区别于平方损失对带符号幅度的平衡。

样本 0、0、9 的均值为 3，中位数为 0。在 3 处绝对误差总和为 12，在 0 处为 9。从零稍向右移会使两个残差变差，仅改善一个。

```math
L_1(c)=\sum_i |y_i-c|,\qquad \partial L_1(c)=\sum_i\partial |c-y_i|
```

```math
L_1(3)=3+3+6=12,\qquad L_1(0)=0+0+9=9
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def absolute_loss(values, estimate):
    return sum(abs(y-estimate) for y in values)

print(absolute_loss([0,0,9],3))
```

## 对照实验与工程含义

在相同观测上比较中位数与均值。将正的目标值改得更极端，中位数仍固定。说明两个拟合预测器会如何变化。

```python
print(absolute_loss([0,0,9],0))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_absolute_loss_baseline test_examples.WorkedExamples.test_absolute_loss_intervention
```

## 英文面试与独立检查

**独立练习。** 对 [0,9]，哪些常数最小化绝对损失？最优解唯一吗？

Why might Huber loss help with noisy labels?

Huber 损失为何可能适合噪声标签？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-07)

[一手资料](https://docs.pytorch.org/docs/stable/generated/torch.nn.L1Loss.html)
