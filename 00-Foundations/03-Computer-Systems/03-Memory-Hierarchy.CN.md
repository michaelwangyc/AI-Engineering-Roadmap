# 03 · 存储层次

[English](03-Memory-Hierarchy.md) · [简体中文](03-Memory-Hierarchy.CN.md) · [目录](README.CN.md) · [← CPU 与指令执行](02-CPU-and-Instruction-Execution.CN.md) · [缓存与内存访问 →](04-Cache-and-Memory-Access.CN.md)

## 问题与先修

小而近的缓存降低常见访问延迟，远端层提供容量。平均访问时间需用各层条件未命中率计算。未命中代价要加到已经付出的查找时间上。

先修阅读 · [CPU 与指令执行](02-CPU-and-Instruction-Execution.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：L1 未命中率翻倍，保持条件 L2 未命中率固定，预测平均访问延迟。

## 推导与手算实例

逐层使用全期望公式。所有请求都支付第一次查找，只有未命中者支付第二次，两层同时未命中才访问主存。若给出的是全局 L2 未命中率，它已包含首层未命中，再乘一次会低估流量。

L1 查找为 1 ns，10% 请求另花 5 ns 查 L2，其中 20% 还需 80 ns。平均 3.1 ns，全部访问中仅 2% 到主存。

```math
T=t_1+m_1(t_2+m_2t_m)
```

```math
T=1+0.1(5+0.2\times80)=3.1\;\mathrm{ns}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def memory_time(l1,miss1,l2,miss2,ram):
    return l1+miss1*(l2+miss2*ram)

print(memory_time(1,.1,5,.2,80))
```

## 对照实验与工程含义

让每次请求都命中 L1。即使 DRAM 很慢，更深层代价也消失。敏感性分析应每次仅改变一个条件未命中率。

```python
print(memory_time(1,0,5,.2,80))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_memory_time_baseline test_examples.WorkedExamples.test_memory_time_intervention
```

## 英文面试与独立检查

**独立练习。** L1 未命中率翻倍，保持条件 L2 未命中率固定，预测平均访问延迟。

Why might elapsed time per load be lower than this average?

实测每次加载耗时为何可能更低？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-03)

[一手资料](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
