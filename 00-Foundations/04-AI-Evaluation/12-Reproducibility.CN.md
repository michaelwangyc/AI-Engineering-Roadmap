# 12 · 可复现性

[English](12-Reproducibility.md) · [简体中文](12-Reproducibility.CN.md) · [目录](README.CN.md) · [← 错误分析与回归测试](11-Error-Analysis-and-Regression-Testing.CN.md) · [评估项目与面试 →](13-Evaluation-Project-and-Interview.CN.md)

## 问题与先修

可复现评估（reproducible evaluation）固定输入、计分规则和配置，记录随机来源并保存原始结果。种子仅控制特定生成器。稳定输入顺序与明确版本使配对比较可审计。

先修阅读 · [错误分析与回归测试](11-Error-Analysis-and-Regression-Testing.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：两结果文件任务 ID 相同但评分器版本不同，仅配对是否足够？

## 推导与手算实例

结果表是从稳定任务键到观测的映射。比较前先核对键集合一致，再用合理容差比较标签或数值，并显式保存缺失状态。用零填充缺失会同时改变样本组成和差值，也会丢失原因。

同样均值 .5 的两次运行可能分别为 [1,0] 与 [0,1]。均值一致却每个任务都改变。应保存稳定标识，同时比较对齐结果与汇总量。

```math
\bar x=\sum_i x_i/n
```

```math
\bar x_A=\bar x_B=1/2,\qquad \sum_i\mathbf1[A_i\ne B_i]=2
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def disagreements(first,second):
    if first.keys()!=second.keys():
        raise ValueError('task sets differ')
    return sum(value!=second[key] for key,value in first.items())

print(disagreements({'a':1,'b':0},{'b':1,'a':0}))
```

## 对照实验与工程含义

保留标识和分数，打乱行顺序。按 ID 对齐后比较仍相同；按位置比较可能误报回归。

```python
print(disagreements({'a':1,'b':0},{'b':0,'a':1}))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_disagreements_baseline test_examples.WorkedExamples.test_disagreements_intervention
```

## 英文面试与独立检查

**独立练习。** 两结果文件任务 ID 相同但评分器版本不同，仅配对是否足够？

Why might identical seeds still give different results?

为何相同种子仍可能产生不同结果？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-12)

[一手资料](https://docs.pytorch.org/docs/stable/notes/randomness.html)
