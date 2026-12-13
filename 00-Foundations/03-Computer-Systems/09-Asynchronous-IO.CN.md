# 09 · 异步输入输出

[English](09-Asynchronous-IO.md) · [简体中文](09-Asynchronous-IO.CN.md) · [目录](README.CN.md) · [← 并发与同步](08-Concurrency-and-Synchronization.CN.md) · [网络、TCP 与 RPC →](10-Networking-TCP-and-RPC.CN.md)

## 问题与先修

异步任务（async task）等待 I/O 时可挂起，事件循环转而执行其他就绪任务。并发上限限制在途工作量。若在事件循环上执行阻塞计算，其他请求也会停顿。

先修阅读 · [并发与同步](08-Concurrency-and-Synchronization.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：三槽条件下任务数从九升至十，模型有何变化？

## 推导与手算实例

将任务分成完整批次和可能存在的末尾零散批。最后一批哪怕只有一项也需完整服务时长。任务时长不同时，就绪槽调度可能优于固定分批。真实异步取消可能留下仍在执行的原生 I/O，释放 Python 任务不能证明设备容量已经释放。

十个独立、等长 4 ms 读取每组三个发出，理想情况下需四批即 16 ms。超过设备队列能力后继续增加并发，可能只增加尾延迟。

```math
T=\lceil n/k\rceil t
```

```math
T_3=\lceil10/3\rceil(4)=16\;\mathrm{ms},\qquad T_1=10(4)=40\;\mathrm{ms}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import math

def io_waves(items,limit,service):
    return math.ceil(items/limit)*service

print(io_waves(10,3,4))
```

## 对照实验与工程含义

将并发限制为一，十次等待全部串行。与三槽情况比较，说明有限带宽的真实设备为何可能达不到理想重叠。

```python
print(io_waves(10,1,4))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_io_waves_baseline test_examples.WorkedExamples.test_io_waves_intervention
```

## 英文面试与独立检查

**独立练习。** 三槽条件下任务数从九升至十，模型有何变化？

What should happen when a caller cancels?

调用方取消时应如何处理？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-09)

[一手资料](https://docs.python.org/3/library/asyncio-task.html)
