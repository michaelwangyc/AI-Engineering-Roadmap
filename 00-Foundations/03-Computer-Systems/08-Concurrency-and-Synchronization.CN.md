# 08 · 并发与同步

[English](08-Concurrency-and-Synchronization.md) · [简体中文](08-Concurrency-and-Synchronization.CN.md) · [目录](README.CN.md) · [← 进程与线程](07-Processes-and-Threads.CN.md) · [异步输入输出 →](09-Asynchronous-IO.CN.md)

## 问题与先修

自增由读、计算和写组成。即使每次读写都原子，步骤交错仍可能丢失更新。应以锁或合适的原子原语保护整个读改写操作。

先修阅读 · [进程与线程](07-Processes-and-Threads.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：仅给读取加锁是否足够？给出具体反例顺序。

## 推导与手算实例

把各工作单元读到的值与共享内存分开记录。一旦二者都加载了旧值，后续写入无法恢复缺失的依赖。仅对写入加锁不能修复这种交错。应在读前获取保护、写后释放，使操作可串行化。

两个工作单元都在对方写入前读到零，各算得一并写入，结果为一。可串行化执行结果为二。确定性回放可将竞争条件与时序噪声分开。

```math
x_{final}=x_0+\sum_i\Delta_i
```

```math
r_A=r_B=0,\quad w_A=r_A+1=1,\quad w_B=r_B+1=1
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def replay_increment(events):
    x=0
    local={}
    for worker,op in events:
        if op=='read':
            local[worker]=x
        else:
            x=local[worker]+1
    return x

print(replay_increment([(0,'read'),(1,'read'),(0,'write'),(1,'write')]))
```

## 对照实验与工程含义

将同样操作串行为两个临界区。第二次读取能看到第一次写入。输入和操作数量相同，但先行发生关系改变。

```python
print(replay_increment([(0,'read'),(0,'write'),(1,'read'),(1,'write')]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_replay_increment_baseline test_examples.WorkedExamples.test_replay_increment_intervention
```

## 英文面试与独立检查

**独立练习。** 仅给读取加锁是否足够？给出具体反例顺序。

When can private accumulators outperform a shared lock?

何时私有累加器能优于共享锁？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-08)

[一手资料](https://docs.python.org/3/library/threading.html)
