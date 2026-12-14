# A08 · 智能体运行时 · Agent Runtime

[English](A08-Agent-Runtime.md) · [简体中文](A08-Agent-Runtime.CN.md) · ← [A07-Agent-Architecture](A07-Agent-Architecture.CN.md) · [目录 / Index](README.CN.md) · [A09-Memory](A09-Memory.CN.md) →

## 概览与动机

调用方停止等待的瞬间工单可能已提交。即使规划器没有新决策，智能体运行时（Agent Runtime）也要管理执行状态。

**先修** · [11-Distributed-Systems-Fundamentals.CN](../00-Foundations/03-Computer-Systems/11-Distributed-Systems-Fundamentals.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_cancel` 并论证一种设计改动。

## 工作机制

把检索、验证、尝试与终态建模为状态。入口与每次尝试前检查取消。超时也消耗一次尝试。把副作用与记忆更新放入同一事务。响应丢失令调用方无法确定结果。重开存储后用原请求键核对。

## 推导

b 为调用方尝试预算，h 为技能上限。每次尝试两个余额都减一。j 次后较小余额等于初始最小值减 j。零时停止，因此持续故障时也能证明终止。

```math
B_j=\min(b,h)-j,\qquad 0\le j\le\min(b,h)
```

## 综合例题

工单 b=5、h=2，余额依次 2、1、0。down 下轨迹为 search、ticket、timeout、ticket、timeout，状态 unknown。若取消发生在检索与尝试之间，轨迹止于 search，无写入。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_cancel
python3 -B - <<'PY'
from forge import *
a = Forge()
print(Forge().run("disk",skill="ticket",scopes=["read","write"],steps=5,fault="down"))
a.db.close()
PY
```

Python 3.12 实测

```text
{'status': 'unknown', 'trace': ['search', 'ticket', 'timeout', 'ticket', 'timeout']}
```

## 回归测试精读

用按序返回标志的取消回调。只在入口检查会漏掉检索期间发生的取消。如果丢失回复后才取消，即使返回 cancelled 也要查询持久状态。

```python
def test_cancel(self):
    flags = iter([False,True])
    self.assertEqual(self.a.run("disk",cancel=lambda:next(flags),**WRITE)["status"],"cancelled")
    self.assertEqual(self.count(),0)
```

## 工程取舍与总结

步数上限无法中断阻塞 RPC。需引入绝对截止时间（deadline），下传剩余时间并预留清理时间。提交后取消需要核对或补偿。

## 独立练习

证据有效但 b=0 时结果如何？

## Interview · Agent Runtime

1. Who owns termination?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_cancel`?
4. When is compensation needed?
5. Why is a ticket present after timeout?
6. Where would you checkpoint?
7. Predict the result with b=0 and valid evidence.

[Answers / 参考答案](Answers.CN.md#a08) · [Primary reading / 原始资料](https://www.sqlite.org/atomiccommit.html)

[English](A08-Agent-Runtime.md) · [简体中文](A08-Agent-Runtime.CN.md) · ← [A07-Agent-Architecture](A07-Agent-Architecture.CN.md) · [目录 / Index](README.CN.md) · [A09-Memory](A09-Memory.CN.md) →
