# 14 · 实现、实验与面试

[English](14-Implementation-Experiments-and-Interview.md) · [简体中文](14-Implementation-Experiments-and-Interview.CN.md) · [目录](README.CN.md) · [← 机器学习评估](13-ML-Evaluation.CN.md)

## 问题与先修

建立仅在训练集拟合的基线，并在分布变化的留出集上检验。查看测试标签前冻结预测器。端到端检查应覆盖拟合、计分与划分边界。

先修阅读 · [机器学习评估](13-ML-Evaluation.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：将训练和测试标签同时加十。哪些预测与误差量改变？

## 推导与手算实例

程序接口应拆分拟合与测量。拟合阶段读取训练目标向量并返回一个标量；计分阶段将该标量用于每个留出样例。集成测试可修改测试标签，要求保存的预测器固定而损失改变。

训练标签 [1,2,3] 给出预测 2。留出标签 [3,5] 的误差为 1 和 3，均方误差为 5。若在留出标签上拟合，预测变为 4，造成误导性的结果 1。

```math
\mathrm{MSE}_{test}=n^{-1}\sum_i(y_i-\bar y_{train})^2
```

```math
\bar y_{train}=2,\qquad [(3-2)^2+(5-2)^2]/2=5
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import statistics

def evaluate_constant(train,test):
    prediction=statistics.mean(train)
    return statistics.mean((y-prediction)**2 for y in test)

print(evaluate_constant([1,2,3],[3,5]))
```

## 对照实验与工程含义

故意在测试标签上拟合，与干净实验比较。此负对照量化了本数据中泄漏的方向，报告时须明确标注。

```python
print(evaluate_constant([3,5],[3,5]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_evaluate_constant_baseline test_examples.WorkedExamples.test_evaluate_constant_intervention
```

## 英文面试与独立检查

**独立练习。** 将训练和测试标签同时加十。哪些预测与误差量改变？

How would you defend a claimed improvement?

如何论证模型改善？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-14)

[一手资料](https://scikit-learn.org/stable/common_pitfalls.html)

## 综合实践

[train_experiment.py](train_experiment.py) · [Results / 实测结果](Results.md)

```bash
python3 train_experiment.py
```
