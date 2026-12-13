# 05 · 监督与无监督学习

[English](05-Supervised-and-Unsupervised-Learning.md) · [简体中文](05-Supervised-and-Unsupervised-Learning.CN.md) · [目录](README.CN.md) · [← 机器学习基础](04-Machine-Learning-Fundamentals.CN.md) · [泛化、偏差与方差 →](06-Generalization-Bias-and-Variance.CN.md)

## 问题与先修

监督学习（supervised learning）用已知目标评价预测。聚类中簇归属是隐变量。Lloyd 迭代交替进行最近中心分配和均值更新；每步固定一组变量，最小化另一组变量上的平方距离。

先修阅读 · [机器学习基础](04-Machine-Learning-Fundamentals.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：从中心 1 和 9 开始，增加观测 100。重新分配之前先预测第一轮更新。

## 推导与手算实例

固定分配，对一个中心求导，只有分给它的点有贡献。令导数为零得到这些点的均值。反过来，中心固定时目标可按点分开，选择最近中心就能最小化每项。这两点均不能保证任意初始化都得到全局最优联合解。

数据 0、2、8、10，中心 0、10 时左右各两点归到同一簇。把中心更新为 1 和 9，目标从 8 降至 4。

```math
J=\sum_i (x_i-\mu_{z_i})^2
```

```math
J_{old}=0^2+2^2+2^2+0^2=8,\qquad J_{new}=4(1^2)=4
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def clustering_loss(xs, centers):
    return sum(min((x-c)**2 for c in centers) for x in xs)

print(clustering_loss([0,2,8,10],[1,9]))
```

## 对照实验与工程含义

固定分配并比较中心移动前后的目标。下降源于样本均值最小化簇内平方误差。若距离相同，需要确定性的分配规则。

```python
print(clustering_loss([0,2,8,10],[0,10]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_clustering_loss_baseline test_examples.WorkedExamples.test_clustering_loss_intervention
```

## 英文面试与独立检查

**独立练习。** 从中心 1 和 9 开始，增加观测 100。重新分配之前先预测第一轮更新。

Does a smaller objective establish more meaningful categories?

目标更小是否说明类别更有意义？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-05)

[一手资料](https://scikit-learn.org/stable/modules/clustering.html)
