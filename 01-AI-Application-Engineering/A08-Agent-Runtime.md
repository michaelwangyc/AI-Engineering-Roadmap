# A08 · Agent Runtime

[English](A08-Agent-Runtime.md) · [简体中文](A08-Agent-Runtime.CN.md) · ← [A07-Agent-Architecture](A07-Agent-Architecture.md) · [目录 / Index](README.md) · [A09-Memory](A09-Memory.md) →

## Overview and motivation

A ticket may commit just as the caller stops waiting. The agent runtime owns execution state even when the planner has no new decision.

**Prerequisite** · [11-Distributed-Systems-Fundamentals](../00-Foundations/03-Computer-Systems/11-Distributed-Systems-Fundamentals.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_cancel` and defend a change to the design.

## Mechanism

Model search, validation, attempt and terminal outcome as states. Check cancellation on entry and immediately before an attempt. Consume an attempt even on timeout. Persist the effect and memory update in one transaction. A lost reply leaves the caller uncertain. Reopen storage and reconcile using the same request key.

## Derivation

Let b be caller attempts and h the skill cap. Each attempt reduces both remaining counts by one. After j attempts the smaller balance is the initial minimum minus j. Stop at zero, giving a termination argument even during a permanent outage.

```math
B_j=\min(b,h)-j,\qquad 0\le j\le\min(b,h)
```

## Worked example

For ticket with b=5 and h=2 the balances are 2,1,0. Under down the trace records search, ticket, timeout, ticket, timeout. Status is unknown. If cancellation arrives between search and attempt, the trace ends at search and no row is written.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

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

Observed on Python 3.12

```text
{'status': 'unknown', 'trace': ['search', 'ticket', 'timeout', 'ticket', 'timeout']}
```

## Reading the regression test

Use a cancellation callback with a sequence of values. A flag checked only on entry misses cancellation during retrieval. If cancellation follows a lost reply, query durable state even when the returned status is cancelled.

```python
def test_cancel(self):
    flags = iter([False,True])
    self.assertEqual(self.a.run("disk",cancel=lambda:next(flags),**WRITE)["status"],"cancelled")
    self.assertEqual(self.count(),0)
```

## Engineering trade-offs and summary

A step bound cannot interrupt a blocked RPC. Add an absolute deadline, propagate remaining time downstream and reserve cleanup time. Cancellation after a commit requires reconciliation or compensation.

## Independent exercise

Predict the result with b=0 and valid evidence.

## Interview · Agent Runtime

1. Who owns termination?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_cancel`?
4. When is compensation needed?
5. Why is a ticket present after timeout?
6. Where would you checkpoint?
7. Predict the result with b=0 and valid evidence.

[Answers / 参考答案](Answers.md#a08) · [Primary reading / 原始资料](https://www.sqlite.org/atomiccommit.html)

[English](A08-Agent-Runtime.md) · [简体中文](A08-Agent-Runtime.CN.md) · ← [A07-Agent-Architecture](A07-Agent-Architecture.md) · [目录 / Index](README.md) · [A09-Memory](A09-Memory.md) →
