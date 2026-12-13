# 02 · 概率与统计

[English](02-Probability-and-Statistics.md) · [简体中文](02-Probability-and-Statistics.CN.md) · [目录](README.CN.md) · [← AI 线性代数](01-Linear-Algebra.CN.md) · [数值计算 →](03-Numerical-Computing.CN.md)

## 问题与先修

条件概率（conditional probability）改变分母中的总体。分类器报警选出的样本与所有请求组成不同。利用联合概率可推导报警组的构成。

先修阅读 · [AI 线性代数](01-Linear-Algebra.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：缺陷率改为 2% 且检测器不变，为一万个请求构建四格表。再将误报率减半，计算精确率变化。

## 推导与手算实例

先画联合事件表。分子计数缺陷且报警的样本，分母计数所有报警。条件概率乘对应群体的先验后，原本分母不同的两个率都变成相对于同一总体的概率质量。因此直接平均灵敏度与误报率无法得到后验。

1000 个请求中 10 个有缺陷，9 个触发报警；另有 99 个正常请求报警。灵敏度达 90%，但精确率仅 9/108。

```math
P(D\mid A)=\frac{P(A\mid D)P(D)}{P(A\mid D)P(D)+P(A\mid \neg D)P(\neg D)}
```

```math
P(D,A)=0.01(0.9)=0.009,\quad P(A)=0.009+0.99(0.1)=0.108,\quad P(D\mid A)=1/12
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import statistics

def posterior(prior, sensitivity, false_alarm):
    positive = prior * sensitivity
    return positive / (positive + (1-prior)*false_alarm)

print(posterior(.01,.9,.1))
```

## 对照实验与工程含义

保持两个条件概率不变，把先验从 .01 提高到 .5。在 1000 个样本中期望有 450 个真报警、50 个误报警。同一检测器的报警信息量显著提高。

```python
print(posterior(.5,.9,.1))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_posterior_baseline test_examples.WorkedExamples.test_posterior_intervention
```

## 英文面试与独立检查

**独立练习。** 缺陷率改为 2% 且检测器不变，为一万个请求构建四格表。再将误报率减半，计算精确率变化。

Why does deployment prevalence affect precision?

部署中的缺陷率为何影响精确率？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-02)

[一手资料](https://docs.python.org/3/library/statistics.html)
