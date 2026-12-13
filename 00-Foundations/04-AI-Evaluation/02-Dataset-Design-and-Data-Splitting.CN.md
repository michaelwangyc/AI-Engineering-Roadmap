# 02 · 数据集设计与划分

[English](02-Dataset-Design-and-Data-Splitting.md) · [简体中文](02-Dataset-Design-and-Data-Splitting.CN.md) · [目录](README.CN.md) · [← 评估基础](01-Evaluation-Fundamentals.CN.md) · [分类与回归指标 →](03-Classification-and-Regression-Metrics.CN.md)

## 问题与先修

独立单位须匹配部署问题。同源文档、模板变体和重复用户均可能连接训练及测试行。在生成派生样例前按来源或时间切分。

先修阅读 · [评估基础](01-Evaluation-Fundamentals.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：哪种划分测试向已知用户后续访问的迁移？

## 推导与手算实例

列出从原始主体经来源记录到派生样例的生成图。划分应置于可能复制来源特征的操作之前。预测未来时还应约束特征和标签的可用时间。即使主体不相交，预测时刻以后才形成的特征仍会泄漏。

A1、A2、B1、B2 属于两个用户。按行划分 A1、B1 与 A2、B2 会共享两个用户。将 B 的所有记录留出可使共享用户为零，测量向新用户迁移的表现。

```math
G_{train}\cap G_{test}=\varnothing
```

```math
\{A,B\}\cap\{A,B\}=\{A,B\},\qquad\{A\}\cap\{B\}=\varnothing
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def overlap(train_groups,test_groups):
    return len(set(train_groups).intersection(test_groups))

print(overlap(['A','B'],['A','B']))
```

## 对照实验与工程含义

按完整主体划分。既要验证集合不相交，也要检查测试主体数是否足够。无重叠本身不能证明代表性。

```python
print(overlap(['A','A'],['B','B']))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_overlap_baseline test_examples.WorkedExamples.test_overlap_intervention
```

## 英文面试与独立检查

**独立练习。** 哪种划分测试向已知用户后续访问的迁移？

Can a deduplicated random split still leak?

去重后的随机划分仍会泄漏吗？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-02)

[一手资料](https://scikit-learn.org/stable/modules/cross_validation.html)
