# 13 · 性能测量与剖析

[English](13-Performance-Measurement-and-Profiling.md) · [简体中文](13-Performance-Measurement-and-Profiling.CN.md) · [目录](README.CN.md) · [← 存储系统](12-Storage-Systems.CN.md) · [并行计算基础 →](14-Parallel-Computing-Fundamentals.CN.md)

## 问题与先修

性能剖析（profiling）将耗时归因到组件。其他工作固定时，优化热点只能改变该部分开销。测量工具会扰动短操作，因此需摊薄开销并端到端验证。

先修阅读 · [存储系统](12-Storage-Systems.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：热点占 60%，该组件无限提速时整体极限是多少？

## 推导与手算实例

将原耗时归一化为一。未变部分贡献原时长，改善部分贡献原时长除以局部提速。两者之和取倒数即整体提速。推导假定互不重叠的串行组件，重叠内核需要分析关键路径。

100 ms 请求中内核占 60 ms。将内核提速三倍，总时间为 40+20=60 ms，整体提速 1.667 倍。更改后其他瓶颈可能占主导。

```math
S=1/[(1-p)+p/s]
```

```math
T_{new}=40+60/3=60\;\mathrm{ms},\qquad S=100/60=5/3
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def overall_speedup(fraction,factor):
    return 1/(1-fraction+fraction/factor)

print(overall_speedup(.6,3))
```

## 对照实验与工程含义

用无实际变更作为对照。预测提速为一；若实测仍有变化，可估计运行波动或负载不匹配。

```python
print(overall_speedup(.6,1))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_overall_speedup_baseline test_examples.WorkedExamples.test_overall_speedup_intervention
```

## 英文面试与独立检查

**独立练习。** 热点占 60%，该组件无限提速时整体极限是多少？

Why can profiler time sums exceed elapsed time?

为何剖析器耗时相加可能超过墙钟时间？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-13)

[一手资料](https://www.cs.cmu.edu/~18742/papers/Amdahl1967.pdf)
