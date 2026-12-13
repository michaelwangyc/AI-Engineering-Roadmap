# 04 · 机器学习基础

[English](04-Machine-Learning-Fundamentals.md) · [简体中文](04-Machine-Learning-Fundamentals.CN.md) · [目录](README.CN.md) · [← 数值计算](03-Numerical-Computing.CN.md) · [监督与无监督学习 →](05-Supervised-and-Unsupervised-Learning.CN.md)

## 问题与先修

经验风险（empirical risk）是样本损失均值。拟合通过最小化该均值选择参数。部署风险取决于未来样本分布和不同错误的代价。

先修阅读 · [数值计算](03-Numerical-Computing.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：若观测 6 权重翻倍，推导最优常数。

## 推导与手算实例

对标量预测逐项求平方残差的导数。最优点处有符号残差和必须为零。二阶导数为二且独立于标签，证明驻点是唯一最小值。计算留出风险时须应用拟合所得常数，不能重新估计。

响应为 1、2、6 时最小二乘常数为 3。残差为 −2、−1、3，风险为 14/3。这个常数基线能帮助判断特征是否提供额外预测信息。

```math
R(c)=n^{-1}\sum_i(y_i-c)^2,\qquad R'(c)=2(c-\bar y)
```

```math
\bar y=(1+2+6)/3=3,\qquad R(3)=(4+1+9)/3=14/3
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import statistics

def constant_risk(ys):
    center = statistics.mean(ys)
    return statistics.mean((y-center)**2 for y in ys)

print(constant_risk([1,2,6]))
```

## 对照实验与工程含义

把 6 换成 60 并检查新最优值。平方会放大异常点的影响。参数估计和目标值都会改变，但两者单位不同。

```python
print(constant_risk([1,2,60]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_constant_risk_baseline test_examples.WorkedExamples.test_constant_risk_intervention
```

## 英文面试与独立检查

**独立练习。** 若观测 6 权重翻倍，推导最优常数。

What if one customer contributes most observations?

若单个客户贡献大多数观测怎么办？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-04)

[一手资料](https://scikit-learn.org/stable/modules/linear_model.html)
