# 03 · 分类与回归指标

[English](03-Classification-and-Regression-Metrics.md) · [简体中文](03-Classification-and-Regression-Metrics.CN.md) · [目录](README.CN.md) · [← 数据集设计与划分](02-Dataset-Design-and-Data-Splitting.CN.md) · [语言模型评估 →](04-Language-Model-Evaluation.CN.md)

## 问题与先修

分类计数区分误报和漏报，阈值决定工作点。回归误差保留幅度，MAE 与目标同单位，RMSE 更强调大残差。应根据决策单位选择指标。

先修阅读 · [数据集设计与划分](02-Dataset-Design-and-Data-Splitting.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：将每个回归残差幅度翻倍，MAE、MSE、RMSE 如何变化？

## 推导与手算实例

精确率以阳性预测数为分母，召回率以实际阳性数为分母，二者使用同一真阳性分子。取调和平均并约分可得计数公式。真阴性消去，因此加入容易判断的阴性不会改变 F1。部署中的阴性组成改变仍可能改变精确率。

真阳性 8、假阳性 2、漏报 6 时，精确率 .8、召回率 4/7、F1 为 2/3。回归残差 [0,0,6] 的 MAE 为 2，RMSE 为 √12。

```math
F_1=2TP/(2TP+FP+FN)
```

```math
P=8/10,\qquad R=8/14,\qquad F_1=16/(16+2+6)=2/3
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import math

def f1(tp,fp,fn):
    denominator=2*tp+fp+fn
    return 2*tp/denominator if denominator else math.nan

print(f1(8,2,6))
```

## 对照实验与工程含义

保留阳性样本并去掉所有错误。精确率、召回率和 F1 都应为一，再单独推导无阳性的未定义情况。

```python
print(f1(8,0,0))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_f1_baseline test_examples.WorkedExamples.test_f1_intervention
```

## 英文面试与独立检查

**独立练习。** 将每个回归残差幅度翻倍，MAE、MSE、RMSE 如何变化？

What if a slice contains no positives and no predictions?

某分层既无阳性也无阳性预测怎么办？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-03)

[一手资料](https://scikit-learn.org/stable/modules/model_evaluation.html)
