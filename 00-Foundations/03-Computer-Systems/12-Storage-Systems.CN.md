# 12 · 存储系统

[English](12-Storage-Systems.md) · [简体中文](12-Storage-Systems.CN.md) · [目录](README.CN.md) · [← 分布式系统基础](11-Distributed-Systems-Fundamentals.CN.md) · [性能测量与剖析 →](13-Performance-Measurement-and-Profiling.CN.md)

## 问题与先修

块设备按块传输数据，块通常大于应用记录。读放大（read amplification）度量每一有效字节对应的物理读取量。训练随机抽取短样本时，布局和局部性会影响开销。

先修阅读 · [分布式系统基础](11-Distributed-Systems-Fundamentals.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：一条 128 字节记录横跨两个冷块，读放大为多少？

## 推导与手算实例

计数字节前先指定存储层。应用读取、文件系统读取和物理设备读取的长度可能不同。用指定层取回的字节除以应用实际消耗的有效载荷。若预取数据多半未用，顺序预取可能改善延迟又提高读放大。

冷读一个位于 4096 字节块内的 128 字节记录，放大为 32 倍。读取同一缓存块中相邻的 16 条记录，可摊薄到 2 倍。跨块则需重新计算。

```math
A=B_{physical}/B_{useful}
```

```math
A_{one}=4096/128=32,\qquad A_{packed}=4096/(16\times128)=2
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def read_amplification(blocks,block_bytes,records,record_bytes):
    return blocks*block_bytes/(records*record_bytes)

print(read_amplification(1,4096,16,128))
```

## 对照实验与工程含义

每个加载块只用一条记录以消除局部性。有效字节减少、每块物理字节固定。热缓存会破坏冷读假设。

```python
print(read_amplification(1,4096,1,128))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_read_amplification_baseline test_examples.WorkedExamples.test_read_amplification_intervention
```

## 英文面试与独立检查

**独立练习。** 一条 128 字节记录横跨两个冷块，读放大为多少？

How would you test whether packing records helps?

如何检验打包记录是否有益？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-12)

[一手资料](https://pages.cs.wisc.edu/~remzi/OSTEP/)
