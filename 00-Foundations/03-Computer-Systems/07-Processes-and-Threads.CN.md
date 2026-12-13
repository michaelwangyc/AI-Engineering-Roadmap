# 07 · 进程与线程

[English](07-Processes-and-Threads.md) · [简体中文](07-Processes-and-Threads.CN.md) · [目录](README.CN.md) · [← 操作系统](06-Operating-Systems.CN.md) · [并发与同步 →](08-Concurrency-and-Synchronization.CN.md)

## 问题与先修

进程（process）通常拥有独立虚拟地址空间。线程（thread）共享进程内存，同时具有各自的栈和调度状态。共享降低协调成本，也要求明确可变状态的所有权。

先修阅读 · [操作系统](06-Operating-Systems.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：两个工作单元分别写初始共享映射中的不同 4 KiB 页，估计写时复制增加的有效载荷。

## 推导与手算实例

共享页只计一次，私有页按工作单元分别计数。写时复制开始允许相关进程共享物理页，写入则以页为单位产生私有副本。共享大型模型只读权重的开销可能低于虚拟大小总和。每请求临时张量仍会随并发增长。

四个工作单元各需 5 MiB 私有内存并读取共享的 100 MiB 表。理想线程占用为 120 MiB。若进程完全复制则为 420 MiB，只读共享映射可缩小差距。

```math
M_{threads}=M_{shared}+nM_{private}
```

```math
M_{shared}=100+4(5)=120\;\mathrm{MiB},\quad M_{copies}=4(100+5)=420\;\mathrm{MiB}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def resident_model(shared,private,workers):
    return shared+private*workers

print(resident_model(100,5,4))
```

## 对照实验与工程含义

把工作单元减到一个。共享部分固定，私有分配缩减。实际进程可用比例驻留集检验共享假设。

```python
print(resident_model(100,5,1))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_resident_model_baseline test_examples.WorkedExamples.test_resident_model_intervention
```

## 英文面试与独立检查

**独立练习。** 两个工作单元分别写初始共享映射中的不同 4 KiB 页，估计写时复制增加的有效载荷。

Why can summing process RSS overcount memory?

累加各进程 RSS 为何可能高估内存？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-07)

[一手资料](https://docs.kernel.org/filesystems/proc.html)
