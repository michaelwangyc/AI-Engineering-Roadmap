# 13 · 机器学习评估

[English](13-ML-Evaluation.md) · [简体中文](13-ML-Evaluation.CN.md) · [目录](README.CN.md) · [← 训练稳定性](12-Training-Stability.CN.md) · [实现、实验与面试 →](14-Implementation-Experiments-and-Interview.CN.md)

## 问题与先修

验证集用于选择配置，测试集用于选择后的性能估计。若同一主体产生多行数据，随机按行切分可能泄漏主体身份。若决策针对新主体，应按独立主体计算损失。

先修阅读 · [训练稳定性](12-Training-Stability.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：第三个用户新增两次错误。在原九加一样例上计算请求和用户准确率。

## 推导与手算实例

先均匀选用户，再从该用户均匀选请求。展开该抽样过程即可得到用户均值的均值。若从汇总表均匀抽请求，选中用户的概率正比于请求数。该区别同时影响点估计和自助重采样的单位。

一个用户九次预测全对，另一个用户一次预测错误。请求准确率为 .9，用户平均准确率为 .5；两者各自对应不同的部署总体。

```math
R_{\mathrm{macro}}=G^{-1}\sum_g n_g^{-1}\sum_i \ell_{gi}
```

```math
A_{request}=9/(9+1)=0.9,\qquad A_{user}=(9/9+0/1)/2=0.5
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import statistics

def user_accuracy(groups):
    return statistics.mean(statistics.mean(values) for values in groups)

print(user_accuracy([[1]*9,[0]]))
```

## 对照实验与工程含义

删除主导用户的八次重复成功。用户宏平均不变，请求准确率却会改变，这是对聚合单位的直接检验。

```python
print(user_accuracy([[1],[0]]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_user_accuracy_baseline test_examples.WorkedExamples.test_user_accuracy_intervention
```

## 英文面试与独立检查

**独立练习。** 第三个用户新增两次错误。在原九加一样例上计算请求和用户准确率。

Can you tune the threshold on the final test set?

能否在最终测试集选择阈值？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-13)

[一手资料](https://scikit-learn.org/stable/modules/cross_validation.html)
