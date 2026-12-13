# 01 · 评估基础

[English](01-Evaluation-Fundamentals.md) · [简体中文](01-Evaluation-Fundamentals.CN.md) · [目录](README.CN.md) · [数据集设计与划分 →](02-Dataset-Design-and-Data-Splitting.CN.md)

## 问题与先修

先明确决策、目标总体和估计目标（estimand）。样本平均只能估计其抽样与加权方案所代表的期望效用。任务组成改变可能颠倒两个系统的排序。

先修阅读 · [Foundations](../../ROADMAP.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：若困难任务占比从 20% 增至 30%，期望效用变化多少？

## 推导与手算实例

先按任务层条件化并计算各层平均效用，再按总和为一的目标流量占比加权。过采样或欠采样某层可改善估计精度，但把采集占比当成部署占比将改变估计目标。

常规任务占流量 80%、成功率 95%，困难任务成功率 50%，期望成功率 .86。同一系统在按难度均衡的基准上得 .725。

```math
U=\sum_s p_s u_s
```

```math
U=0.8(0.95)+0.2(0.5)=0.86
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def weighted_score(shares,scores):
    return sum(p*x for p,x in zip(shares,scores))

print(weighted_score([.8,.2],[.95,.5]))
```

## 对照实验与工程含义

固定分层分数，仅改变负载权重。新分数衡量不同总体。基准和流量分布不同时，应记录两个总体。

```python
print(weighted_score([.5,.5],[.95,.5]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_weighted_score_baseline test_examples.WorkedExamples.test_weighted_score_intervention
```

## 英文面试与独立检查

**独立练习。** 若困难任务占比从 20% 增至 30%，期望效用变化多少？

Which score should support launch?

上线决策应采用哪个分数？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-01)

[一手资料](https://scikit-learn.org/stable/modules/model_evaluation.html)
