# 05 · 任务成功指标

[English](05-Task-Success-Metrics.md) · [简体中文](05-Task-Success-Metrics.CN.md) · [目录](README.CN.md) · [← 语言模型评估](04-Language-Model-Evaluation.CN.md) · [统计显著性 →](06-Statistical-Significance.CN.md)

## 问题与先修

任务成功要求所有必要条件同时满足。应评价用户可见结果，把失败、超时及无效输出计入分母。工作流重试会增加请求数，却未必增加完成任务数。

先修阅读 · [语言模型评估](04-Language-Model-Evaluation.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：同一用户任务重试两次后成功，分母如何选？

## 推导与手算实例

把每项验收规则表示为逐任务布尔变量。仅当全部为一时，指示变量的乘积才为一。按原始任务 ID 对乘积取平均。若改为把各规则平均通过率相乘，就隐含独立假设，而格式错误与内容错误通常相关。

三个输出内容都正确，但一个模式无效，另一个超时。只有一个符合契约。若仅报告已解析输出的正确性，会掩盖两种失败。

```math
S=n^{-1}\sum_i\mathbf1[valid_i\land correct_i\land ontime_i]
```

```math
S=(1+0+0)/3=1/3
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import statistics

def task_success(rows):
    return statistics.mean(all(row) for row in rows)

print(task_success([(1,1,1),(0,1,1),(1,1,0)]))
```

## 对照实验与工程含义

只修复无效和迟到字段。重新统计成功率，再与三个组件通过率的均值比较。合取契约要求联合事件成立。

```python
print(task_success([(1,1,1)]*3))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_task_success_baseline test_examples.WorkedExamples.test_task_success_intervention
```

## 英文面试与独立检查

**独立练习。** 同一用户任务重试两次后成功，分母如何选？

How would you diagnose a lower success rate?

如何诊断成功率下降？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-05)

[一手资料](https://arxiv.org/abs/2211.09110)
