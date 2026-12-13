# 06 · 操作系统

[English](06-Operating-Systems.md) · [简体中文](06-Operating-Systems.CN.md) · [目录](README.CN.md) · [← 虚拟内存与分页](05-Virtual-Memory-and-Paging.CN.md) · [进程与线程 →](07-Processes-and-Threads.CN.md)

## 问题与先修

操作系统（OS）通过调度和隔离复用硬件。可运行任务即使没有 I/O 也可能等待 CPU。应先把响应时间拆为服务与排队时间，再判断代码是否变慢。

先修阅读 · [虚拟内存与分页](05-Virtual-Memory-and-Paging.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：首个作业运行 8 ms，第二个在 9 ms 到达，等待时间是多少？

## 推导与手算实例

同时到达且单个不可抢占服务端时，每项工作都需等候之前所有服务需求之和，因此完成时间是前缀和。真实调度还有抢占、优先级和阻塞。诊断延迟应比较可运行时间与占用 CPU 时间，把睡眠区间与运行队列等待分开。

两个作业同时到达一颗空闲 CPU，按 FIFO 分别执行 8 和 2 ms，响应为 8 和 10 ms。反序后为 2 和 10 ms，平均从 9 降至 6，总服务时间仍为 10 ms。

```math
R_i=W_i+S_i
```

```math
\bar R_{8,2}=(8+10)/2=9,\qquad \bar R_{2,8}=(2+10)/2=6
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import itertools

def fifo_response(durations):
    return list(itertools.accumulate(durations))

print(fifo_response([8,2]))
```

## 对照实验与工程含义

反转顺序但不改变总服务需求。最终完成时间仍为十，首项响应得到改善。区分平均响应与总工期。

```python
print(fifo_response([2,8]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_fifo_response_baseline test_examples.WorkedExamples.test_fifo_response_intervention
```

## 英文面试与独立检查

**独立练习。** 首个作业运行 8 ms，第二个在 9 ms 到达，等待时间是多少？

Why avoid always serving the shortest estimated job?

为何不能总选估计最短作业？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-06)

[一手资料](https://pages.cs.wisc.edu/~remzi/OSTEP/)
