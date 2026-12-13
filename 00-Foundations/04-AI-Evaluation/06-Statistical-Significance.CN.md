# 06 · 统计显著性

[English](06-Statistical-Significance.md) · [简体中文](06-Statistical-Significance.CN.md) · [目录](README.CN.md) · [← 任务成功指标](05-Task-Success-Metrics.CN.md) · [置信区间 →](07-Confidence-Intervals.CN.md)

## 问题与先修

零分布（null distribution）描述指定假设下的波动。若零假设下配对结果的符号可交换，可枚举非零差值的符号翻转。p 值统计在预先指定统计量下至少同等极端的结果比例。

先修阅读 · [任务成功指标](05-Task-Success-Metrics.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：六个不一致配对都同向，求精确双侧符号检验值。

## 推导与手算实例

在对称零假设下，每个不一致配对以一半概率偏向任一系统。配对独立时，胜数服从二项分布。按偏离均衡胜负的绝对值累计双侧尾部。平局没有符号信息，在此条件检验中排除，但报告总体效应时仍要计入。

四个独立且不一致的配对全都偏向 B。16 种符号中，有两种在胜负差绝对值上同等极端，双侧 p=.125。在此规模下，仅有方向一致的证据有限。

```math
p=\#\{s:|T_s|\ge |T_{obs}|\}/2^n
```

```math
p_{two}=2\binom{4}{4}/2^4=2/16=0.125
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import math

def sign_p(wins,losses):
    n=wins+losses
    return sum(math.comb(n,k) for k in range(n+1) if abs(2*k-n)>=abs(wins-losses))/2**n

print(sign_p(4,0))
```

## 对照实验与工程含义

保持不一致样本数固定，使胜负均衡。所有置换都至少与观测到的零差值同样极端，检验无方向性证据。

```python
print(sign_p(2,2))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_sign_p_baseline test_examples.WorkedExamples.test_sign_p_intervention
```

## 英文面试与独立检查

**独立练习。** 六个不一致配对都同向，求精确双侧符号检验值。

Does a small p-value show a large improvement?

小 p 值能说明改进幅度很大吗？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-06)

[一手资料](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)
