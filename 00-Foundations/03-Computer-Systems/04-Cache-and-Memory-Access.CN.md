# 04 · 缓存与内存访问

[English](04-Cache-and-Memory-Access.md) · [简体中文](04-Cache-and-Memory-Access.CN.md) · [目录](README.CN.md) · [← 存储层次](03-Memory-Hierarchy.CN.md) · [虚拟内存与分页 →](05-Virtual-Memory-and-Paging.CN.md)

## 问题与先修

缓存行（cache line）一起传送相邻字节。步幅决定每次迭代能利用多少数据。冷缓存下触达的不同行给出强制流量下界，替换和预取可能增加流量。

先修阅读 · [存储层次](03-Memory-Hierarchy.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：从地址 8 开始读取八个 8 字节元素，计算触达行数。假设自然对齐。

## 推导与手算实例

地址映射到包含该字节的缓存行。整除去掉行内偏移。计数轨迹中不同商的个数，再乘行宽，得到冷启动强制填充字节数。组相联缓存可能反复加载同一行，因此长轨迹还需模拟驱逐。

八个对齐的 8 字节元素占一个 64 字节行。读八个间隔 64 字节的元素会触达八行，为 64 字节有效数据传送 512 字节。未对齐会改变行数。

```math
\mathrm{line}(a)=\lfloor a/L\rfloor
```

```math
B_{cold}=8\times64=512,\qquad B_{useful}=8\times8=64
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def touched_lines(addresses,line_bytes):
    return len({a//line_bytes for a in addresses})

print(touched_lines(range(0,512,64),64))
```

## 对照实验与工程含义

保持八个元素，步幅降至八字节。地址整除后都映射到一行。尝试从偏移八开始以检查跨行情况。

```python
print(touched_lines(range(0,64,8),64))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_touched_lines_baseline test_examples.WorkedExamples.test_touched_lines_intervention
```

## 英文面试与独立检查

**独立练习。** 从地址 8 开始读取八个 8 字节元素，计算触达行数。假设自然对齐。

Does loop tiling always reduce cache misses?

循环分块一定减少未命中吗？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-04)

[一手资料](https://valgrind.org/docs/manual/cg-manual.html)
