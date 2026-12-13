# 13 · 评估项目与面试

[English](13-Evaluation-Project-and-Interview.md) · [简体中文](13-Evaluation-Project-and-Interview.CN.md) · [目录](README.CN.md) · [← 可复现性](12-Reproducibility.CN.md)

## 问题与先修

从配对任务结果、运行预算和延迟要求构建发布决策。观察结果前就规定阈值。候选系统即使提升平均质量，也可能在目标负载上违反运行门槛。

先修阅读 · [可复现性](12-Reproducibility.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：候选系统平均质量改善但违反约定的延迟门槛。报告应包含哪些内容？

## 推导与手算实例

先写逐任务验收谓词，独立应用于两个候选系统，再比较配对结果并检查每项变化。同一综合效用的两个系统可能适合不同部署总体。上线决策还需考虑比较的不确定性，并为每项回归明确责任人。

三个正确响应耗时 80、110、90 ms，期限 100 ms，有效成功率为 2/3。候选系统均为 95 ms 但一个答案错误，也得 2/3。两者失败原因不同，需要分别调查。

```math
U=\sum_i\mathbf1[correct_i\land latency_i\le D]/n
```

```math
U_A=(1+0+1)/3=2/3,\qquad U_B=(1+1+0)/3=2/3
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import statistics

def qualified_rate(correct,latencies,deadline):
    return statistics.mean(ok and t<=deadline for ok,t in zip(correct,latencies,strict=True))

print(qualified_rate([1,1,1],[80,110,90],100))
```

## 对照实验与工程含义

使用综合分相同的候选系统。独立标记正确性与时限失败。若发布决策分别约束可靠性和延迟，仍可区分两个系统。

```python
print(qualified_rate([1,1,0],[95,95,95],100))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_qualified_rate_baseline test_examples.WorkedExamples.test_qualified_rate_intervention
```

## 英文面试与独立检查

**独立练习。** 候选系统平均质量改善但违反约定的延迟门槛。报告应包含哪些内容？

Is a tie sufficient for release?

平局是否足以发布？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-13)

[一手资料](https://arxiv.org/abs/2211.09110)

## 综合实践

[paired_experiment.py](paired_experiment.py) · [Results / 实测结果](Results.md)

```bash
python3 paired_experiment.py
```
