# 01 · 计算机体系结构

[English](01-Computer-Architecture.md) · [简体中文](01-Computer-Architecture.CN.md) · [目录](README.CN.md) · [CPU 与指令执行 →](02-CPU-and-Instruction-Execution.CN.md)

## 问题与先修

指令数、执行周期与时钟频率共同决定执行时间。仅凭主频无法比较不同指令混合的机器。应区分墙钟时间与真正占用 CPU 的时间。

先修阅读 · [Foundations](../../ROADMAP.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：指令数固定时，主频提高 20% 能否抵消 CPI 提高 25%？

## 推导与手算实例

按类别汇总指令数乘该类平均周期，求和后除以总指令数即为总体 CPI。删除廉价指令可能提高平均 CPI，同时降低总周期。解释任一数字前应在相同输入上对比总工作量和计数。

十亿条指令平均 1.5 周期，3 GHz 下耗时 .5 秒。指令减少 20% 但每指令周期翻倍，时间变为 .8 秒。

```math
t=IC\cdot CPI/f
```

```math
t_0=10^9(1.5)/(3\times10^9)=0.5\;\mathrm{s},\qquad t_1=0.8\times10^9(3)/(3\times10^9)=0.8\;\mathrm{s}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def cpu_seconds(instructions,cpi,hz):
    return instructions*cpi/hz

print(cpu_seconds(800_000_000,3,3e9))
```

## 对照实验与工程含义

恢复原指令混合。指令数乘每指令周期得周期，再除以每秒周期得秒。比较计数器时显式检查频率单位。

```python
print(cpu_seconds(1e9,1.5,3e9))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_cpu_seconds_baseline test_examples.WorkedExamples.test_cpu_seconds_intervention
```

## 英文面试与独立检查

**独立练习。** 指令数固定时，主频提高 20% 能否抵消 CPI 提高 25%？

What can invalidate a constant-frequency estimate?

哪些情况会使恒定频率估算失效？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-01)

[一手资料](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
