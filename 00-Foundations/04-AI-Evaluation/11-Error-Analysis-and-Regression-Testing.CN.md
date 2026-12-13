# 11 · 错误分析与回归测试

[English](11-Error-Analysis-and-Regression-Testing.md) · [简体中文](11-Error-Analysis-and-Regression-Testing.CN.md) · [目录](README.CN.md) · [← 延迟、吞吐与成本](10-Latency-Throughput-and-Cost.CN.md) · [可复现性 →](12-Reproducibility.CN.md)

## 问题与先修

总分变化会掩盖回归。配对转移表区分稳定成功、修复和从成功变失败。将可复现失败转成回归用例，同时保留独立评估集。

先修阅读 · [延迟、吞吐与成本](10-Latency-Throughput-and-Cost.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：若修复均属轻微问题但出现一个关键回归，应仅按净增决定发布吗？

## 推导与手算实例

逐任务用候选成功标记减去基线标记。不变贡献零，修复贡献正一，回归贡献负一。按转移类型汇总便得公式。为便于诊断，应同时保留任务 ID、失败类别和产物版本以复现结果变化。

100 个任务中五个失败变成功，四个成功变失败。净增一个百分点，却有四个用例退化。按严重程度分诊，并在相同提示下检查追踪。

```math
\Delta=(N_{fixed}-N_{broken})/N
```

```math
\Delta=(5-4)/100=0.01
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def transitions(before,after):
    pairs=list(zip(before,after,strict=True))
    return pairs.count((0,1)),pairs.count((1,0))

print(transitions([0,1,0,1],[1,0,1,1]))
```

## 对照实验与工程含义

冻结基线并自我比较。两个转移计数均应为零。若有变化，应调查非确定性、配对键和评分稳定性。

```python
print(transitions([1,0,1],[1,0,1]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_transitions_baseline test_examples.WorkedExamples.test_transitions_intervention
```

## 英文面试与独立检查

**独立练习。** 若修复均属轻微问题但出现一个关键回归，应仅按净增决定发布吗？

Why maintain a holdout after creating regression cases?

建立回归用例后为何还要保留留出集？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-11)

[一手资料](https://scikit-learn.org/stable/modules/model_evaluation.html)
