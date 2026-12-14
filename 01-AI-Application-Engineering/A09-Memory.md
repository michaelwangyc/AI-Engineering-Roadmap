# A09 · Memory

[English](A09-Memory.md) · [简体中文](A09-Memory.CN.md) · ← [A08-Agent-Runtime](A08-Agent-Runtime.md) · [目录 / Index](README.md) · [A10-Skills](A10-Skills.md) →

## Overview and motivation

The word again has meaning only for a particular user at a particular time. Memory converts a prior observation into a future retrieval candidate.

**Prerequisite** · [12-Storage-Systems](../00-Foundations/03-Computer-Systems/12-Storage-Systems.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_memory` and defend a change to the design.

## Mechanism

Separate the current working context from persistent state. Store a document pointer under tenant and user instead of copying text. On recall resolve the pointer against current ownership. Successful reads refresh expiry here. A denied proposal must never become a remembered instruction.

## Derivation

With write time w and lifetime L in seconds, age at time t is t−w. Requiring age strictly below L gives an exclusive expiry. Assuming a monotone clock, remaining usable time is clamped at zero.

```math
t-w<L\iff t<w+L,\qquad R(t)=\max(0,w+L-t)
```

## Worked example

Store disk at second 7. With L=60 the cutoff is 67. A bare recall at 66 has one second left. Running again at 66 also writes back, moving the cutoff to 126. At 126 the strict comparison fails.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_memory
python3 -B - <<'PY'
from forge import *
a = Forge()
print((a.run("disk",now=7)["citation"],a.recall("blue","u",67)))
a.db.close()
PY
```

Observed on Python 3.12

```text
('d2', None)
```

## Reading the regression test

Change only the user and keep the tenant constant. A cache keyed solely by tenant would return another user's last document. The two-column predicate is part of the confidentiality contract. Test a later permission change separately.

```python
def test_memory(self):
    self.a.run("disk",now=7)
    self.assertEqual(self.a.run("again",now=66)["citation"],"d2")
    for tenant,user in [("red","u"),("blue","v")]:
        self.assertIsNone(self.a.recall(tenant,user,10))
    self.assertIsNone(self.a.recall("blue","u",126))
```

## Engineering trade-offs and summary

Sliding expiry can keep data alive indefinitely. For hard retention store creation time separately, enforce a maximum age and delete stale rows. Logical expiry alone leaves bytes on disk. Concurrent sessions may need a conversation key.

## Independent exercise

What changes if the read at 66 is only recall?

## Interview · Memory

1. How does a pointer differ from a copy?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_memory`?
4. When is sliding expiry unsafe?
5. Why did a row survive 67?
6. How would you support multiple conversations?
7. What changes if the read at 66 is only recall?

[Answers / 参考答案](Answers.md#a09) · [Primary reading / 原始资料](https://www.sqlite.org/lang_upsert.html)

[English](A09-Memory.md) · [简体中文](A09-Memory.CN.md) · ← [A08-Agent-Runtime](A08-Agent-Runtime.md) · [目录 / Index](README.md) · [A10-Skills](A10-Skills.md) →
