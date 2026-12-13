# 03 · 数值计算

[English](03-Numerical-Computing.md) · [简体中文](03-Numerical-Computing.CN.md) · [目录](README.CN.md) · [← 概率与统计](02-Probability-and-Statistics.CN.md) · [机器学习基础 →](04-Machine-Learning-Fundamentals.CN.md)

## 问题与先修

浮点数（floating point）的间距随绝对值增大。大指数溢出会让代数等价的表达式产生不同结果。在指数归一化中公共平移量可抵消。

先修阅读 · [概率与统计](02-Probability-and-Statistics.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：对 [0,−1000]，区分可忽略项下溢与主导项溢出。如何表示空输入？

## 推导与手算实例

先从求和项中提取最大指数再取对数，其对数作为加法项返回。剩余指数中至少一项等于一，因此任意非空有限向量的和为正。平移后极小项仍可能下溢，但主要贡献得以保留。

对 [1000,1000]，平移后两项均为一，对数配分函数为 1000.693147。对于有限输入，减最大值保证每项指数至多为一。

```math
\log\sum_i e^{x_i}=m+\log\sum_i e^{x_i-m},\quad m=\max_i x_i
```

```math
\log(e^{1000}+e^{1000})=\log(e^{1000}(1+1))=1000+\log 2
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import math

def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x-m) for x in xs))

print(logsumexp([1000,1000]))
```

## 对照实验与工程含义

把输入整体下移 2000。朴素指数会下溢为零，平移后的指数和仍为二。用对数配分函数的平移等变性检验实现。

```python
print(logsumexp([-1000,-1000])+1000)
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_logsumexp_baseline test_examples.WorkedExamples.test_logsumexp_intervention
```

## 英文面试与独立检查

**独立练习。** 对 [0,−1000]，区分可忽略项下溢与主导项溢出。如何表示空输入？

How does an all-masked row change the derivation?

整行被掩码后推导哪里失效？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-03)

[一手资料](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html)
