# 15 · 算术强度与 Roofline

[English](15-Arithmetic-Intensity-and-Roofline.md) · [简体中文](15-Arithmetic-Intensity-and-Roofline.CN.md) · [目录](README.CN.md) · [← 并行计算基础](14-Parallel-Computing-Fundamentals.CN.md) · [系统实验与面试 →](16-Systems-Experiment-and-Interview.CN.md)

## 问题与先修

算术强度（arithmetic intensity）是有效运算量与跨指定存储边界的字节数之比。算力和带宽分别给出性能上界；数据复用只有在实际避免传输的边界才提升强度。

先修阅读 · [并行计算基础](14-Parallel-Computing-Fundamentals.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：若把一次融合乘加从两个 FLOP 改为一个，还需改变什么？

## 推导与手算实例

用运算量除以时间表示性能，算力直接给出上界。每秒传输字节不能超过带宽，因此带宽乘每字节运算量给出同单位的第二个上界。统一融合乘加的计数方式，并注明带宽指缓存还是主存。

设备算力 100 GFLOP/s、带宽 20 GB/s，拐点为 5 FLOP/字节。在 2 FLOP/字节时上界为 40 GFLOP/s。实测若为 25 GFLOP/s，即该上界的 62.5%。

```math
P\le\min(P_{peak},I\,BW)
```

```math
I_{ridge}=100/20=5,\quad P\le\min(100,2\times20)=40\;\mathrm{GFLOP/s}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def roofline(peak,bandwidth,intensity):
    return min(peak,bandwidth*intensity)

print(roofline(100,20,2))
```

## 对照实验与工程含义

强度增至八，带宽约束升至 160 GFLOP/s，而算力将预测封顶在 100。仅进一步复用无法突破该上界。

```python
print(roofline(100,20,8))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_roofline_baseline test_examples.WorkedExamples.test_roofline_intervention
```

## 英文面试与独立检查

**独立练习。** 若把一次融合乘加从两个 FLOP 改为一个，还需改变什么？

Why might tiling improve performance?

分块为何可能提升性能？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-15)

[一手资料](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf)
