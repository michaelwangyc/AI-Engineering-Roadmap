# 11 · 分布式系统基础

[English](11-Distributed-Systems-Fundamentals.md) · [简体中文](11-Distributed-Systems-Fundamentals.CN.md) · [目录](README.CN.md) · [← 网络、TCP 与 RPC](10-Networking-TCP-and-RPC.CN.md) · [存储系统 →](12-Storage-Systems.CN.md)

## 问题与先修

复制（replication）提高可用性，但副本可能看到不同版本。法定人数交集（quorum intersection）是计数性质，结合版本排序与合适协议才可支撑一致性。

先修阅读 · [网络、TCP 与 RPC](10-Networking-TCP-and-RPC.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：五副本、写法定人数四时，写最多容忍多少不可用节点？

## 推导与手算实例

使用容斥原理，读集合与写集合的并集最多等于副本总数。移项得到交集最小值。交集节点需返回适当版本才对读取有帮助。若持久化前就确认写入，故障假设也会改变。

五副本中写获三份确认、读访问三份时至少重叠一份。读两份则可能完全漏掉写集合。并发写仍需额外排序规则。

```math
\lvert R\cap W\rvert\ge\max(0,r+w-n)
```

```math
|R\cap W|=|R|+|W|-|R\cup W|\ge3+3-5=1
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def minimum_overlap(n,reads,writes):
    return max(0,reads+writes-n)

print(minimum_overlap(5,3,3))
```

## 对照实验与工程含义

读法定人数减一。写访问副本 1–3，读访问 4–5，构造出不相交集合，说明下界可达到。

```python
print(minimum_overlap(5,2,3))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_minimum_overlap_baseline test_examples.WorkedExamples.test_minimum_overlap_intervention
```

## 英文面试与独立检查

**独立练习。** 五副本、写法定人数四时，写最多容忍多少不可用节点？

Does an overlapping quorum alone prove linearizability?

法定人数相交本身能证明线性一致性吗？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-11)

[一手资料](https://www.cs.sfu.ca/~vaughan/teaching/401/papers/gifford79.pdf)
