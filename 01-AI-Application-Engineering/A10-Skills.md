# A10 · Skills

[English](A10-Skills.md) · [简体中文](A10-Skills.CN.md) · ← [A09-Memory](A09-Memory.md) · [目录 / Index](README.md) · [A11-Application-Evaluation](A11-Application-Evaluation.md) →

## Overview and motivation

A reusable ticket recipe needs more authority than a lookup. A skill bundles a procedure with explicit input, permissions and a bounded execution policy.

**Prerequisite** · [10-Networking-TCP-and-RPC](../00-Foundations/03-Computer-Systems/10-Networking-TCP-and-RPC.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_skill` and defend a change to the design.

## Mechanism

Resolve a skill by exact name in a trusted registry. The registry declares the final action scope and attempt ceiling. Retrieval is an implicit dependency, so add read before checking caller scopes. Keep untrusted instructions outside the registry. Reject unknown names before fetching evidence.

## Derivation

Each step i needs a set of scopes S. A caller holding G can finish the whole procedure only if every step is covered. Taking the union collects all distinct requirements. Set difference identifies missing grants without inflating the count for repeated reads.

```math
U=\bigcup_{i=1}^{m}S_i,\qquad \text{allow}\iff |U\setminus G|=0
```

## Worked example

Ticket first reads and then writes. The union contains two scopes. A write-only principal lacks read, so the difference has size one and search never starts. With both grants the difference is empty and the skill permits at most two attempts.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_skill
python3 -B - <<'PY'
from forge import *
a = Forge()
print(a.run("disk",skill="ticket",scopes=["write"]))
a.db.close()
PY
```

Observed on Python 3.12

```text
{'status': 'denied', 'trace': []}
```

## Reading the regression test

Trace the early return on an unknown name. Looking up a callable from arbitrary text would let input select unreviewed behavior. Keep the registry closed and add one negative test for each new dependency.

```python
def test_skill(self):
    for options in [dict(skill="delete"),dict(skill="ticket"),dict(skill="ticket",scopes=["write"])]:
        self.assertEqual(self.a.run("disk",**options)["status"],"denied")
    self.assertEqual(self.count(),0)
```

## Engineering trade-offs and summary

Static requirements simplify review but overconstrain optional branches. Split read-only preview from commit and bind approval to the version and arguments. A registry upgrade must invalidate approvals for changed behavior.

## Independent exercise

Add a second read before writing. How many distinct grants remain?

## Interview · Skills

1. What is a skill contract?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_skill`?
4. When should you split a skill?
5. Why does write fail alone?
6. How would you upgrade safely?
7. Add a second read before writing. How many distinct grants remain?

[Answers / 参考答案](Answers.md#a10) · [Primary reading / 原始资料](https://www.rfc-editor.org/rfc/rfc6749#section-3.3)

[English](A10-Skills.md) · [简体中文](A10-Skills.CN.md) · ← [A09-Memory](A09-Memory.md) · [目录 / Index](README.md) · [A11-Application-Evaluation](A11-Application-Evaluation.md) →
