# 08 · A/B 测试与配对评估

[English](08-AB-Testing-and-Paired-Evaluation.md) · [简体中文](08-AB-Testing-and-Paired-Evaluation.CN.md) · [目录](README.CN.md) · [← 置信区间](07-Confidence-Intervals.CN.md) · [基准测试设计 →](09-Benchmark-Design.CN.md)

## 问题与先修

随机化（randomization）在期望上平衡混杂因素。离线配对评估让两个系统处理同一任务，差值可抵消部分难度效应。在线实验应选择能限制干扰的随机化单位。

先修阅读 · [置信区间](07-Confidence-Intervals.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：按用户随机分组仍会出现干扰吗？

## 推导与手算实例

估计不确定性前先做配对相减。差的方差等于两项边际方差之和减两倍协方差，任务难度带来的正相关可提高配对比较精度。若处理改变了哪些任务可被观察，应先处理缺失结果再解释比较。

四项任务上 A 得 [1,0,0,1]，B 得 [1,1,0,1]。差值 [0,1,0,0] 均值 .25。仅一对发生变化，声称普遍改进前应检查不一致的配对。

```math
\hat\Delta=n^{-1}\sum_i(B_i-A_i)
```

```math
\hat\Delta=(0+1+0+0)/4=0.25
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import statistics

def paired_delta(a,b):
    return statistics.mean(y-x for x,y in zip(a,b,strict=True))

print(paired_delta([1,0,0,1],[1,1,0,1]))
```

## 对照实验与工程含义

构造两项方向相反的不一致任务。虽然每项均改变，平均差仍为零。配对转移表能保留此信息。

```python
print(paired_delta([1,0],[0,1]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_paired_delta_baseline test_examples.WorkedExamples.test_paired_delta_intervention
```

## 英文面试与独立检查

**独立练习。** 按用户随机分组仍会出现干扰吗？

What if B times out more often?

若 B 更常超时怎么办？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-08)

[一手资料](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
