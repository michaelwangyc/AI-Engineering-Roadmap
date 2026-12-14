# A07 · Agent Architecture

[English](A07-Agent-Architecture.md) · [简体中文](A07-Agent-Architecture.CN.md) · ← [A06-Model-Context-Protocol](A06-Model-Context-Protocol.md) · [目录 / Index](README.md) · [A08-Agent-Runtime](A08-Agent-Runtime.md) →

## Overview and motivation

A fast path misses flush while a slower path resolves it. Agent architecture determines which decisions can change in response to observations.

**Prerequisite** · [10-Latency-Throughput-and-Cost](../00-Foundations/04-AI-Evaluation/10-Latency-Throughput-and-Cost.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_route` and defend a change to the design.

## Mechanism

Separate policy, executor and verifier. A workflow fixes transitions ahead of time. A ReAct-style controller can choose another action after an observation. Here a deterministic router uses a supplied confidence to choose lexical search or alias review. The verifier rereads the citation via a local session. Agreement checks text integrity only.

## Derivation

Suppose the fast path costs one credit, the review path four and a wrong answer twenty. With calibrated fast success probability p and perfect review, add expected error loss to the fast cost. Compare only affordable paths. Solving the inequality yields the confidence threshold.

```math
1+20(1-p)\le4\iff 20p\ge17\iff p\ge0.85
```

## Worked example

At p=0.6 the expected fast cost is 9. With four credits review finds d1 for flush. With three credits the conservative policy abstains. At p=0.9 the predicted cost is 3 but lexical search actually misses. This single error exposes the danger of assumed calibration.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_route
python3 -B - <<'PY'
from forge import *
a = Forge()
print(assist(Forge(),"flush",.6,4))
a.db.close()
PY
```

Observed on Python 3.12

```text
{'status': 'ok', 'trace': ['review', 'search', 'answer', 'verified'], 'citation': 'd1', 'answer': 'cache reset restart worker'}
```

## Reading the regression test

Compare adaptive with review in comparison.py. Four lexical successes stop early. Four remaining queries each cost one plus four credits. The total is 4+20=24. A wrong nonempty lexical answer bypasses fallback, so add a relevance check before trusting this policy.

```python
def test_route(self):
    self.assertEqual(route(.85,1),"fast")
    self.assertEqual(route(.6,3),"abstain")
    self.assertEqual(assist(self.a,"flush",.6,4)["trace"],["review","search","answer","verified"])
    self.assertEqual(assist(self.a,"flush",.9,4)["status"],"abstain")
```

## Engineering trade-offs and summary

A larger reasoning model may consume more output budget. Measure error by task slice, including abstentions, and charge verification latency. Never substitute a model's self-rating for measured calibration.

## Independent exercise

Give review a 5% error rate. Recompute the break-even point.

## Interview · Agent Architecture

1. What does verification prove?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_route`?
4. When should review run?
5. Why did high confidence fail?
6. How would you replace the planner?
7. Give review a 5% error rate. Recompute the break-even point.

[Answers / 参考答案](Answers.md#a07) · [Primary reading / 原始资料](https://arxiv.org/abs/2210.03629)

[English](A07-Agent-Architecture.md) · [简体中文](A07-Agent-Architecture.CN.md) · ← [A06-Model-Context-Protocol](A06-Model-Context-Protocol.md) · [目录 / Index](README.md) · [A08-Agent-Runtime](A08-Agent-Runtime.md) →
