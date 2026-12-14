# A03 · Context Engineering

[English](A03-Context-Engineering.md) · [简体中文](A03-Context-Engineering.CN.md) · ← [A02-Advanced-RAG](A02-Advanced-RAG.md) · [目录 / Index](README.md) · [A04-Multimodal-Applications](A04-Multimodal-Applications.md) →

## Overview and motivation

An answer loses its source when a long history displaces the citation. Context engineering allocates scarce input space while preserving evidence boundaries.

**Prerequisite** · [02-Tokenization](../00-Foundations/01-LLM-Fundamentals/02-Tokenization.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_pack` and defend a change to the design.

## Mechanism

Reserve instructions, tool definitions and output headroom first. Treat a passage and its ID as an atomic unit. Visit ranked units in order, subtract the cost only on acceptance and skip oversized units. This keeps a later short passage eligible. An empty pack forces abstention.

## Derivation

A shared window of W token slots must cover fixed overhead H, reserved output O and passage costs c. Subtract the first two to obtain B. Selecting binary indicators x to maximize independent relevance v gives a knapsack problem. The lab approximates token counts by whitespace words plus one ID.

```math
\max_{x_i\in\{0,1\}}\sum_i v_i x_i,\qquad \sum_i c_i x_i\le B=W-H-O
```

## Worked example

Let W=16, H=4, O=3. Nine slots remain. Each fixture costs four words plus one ID. Packing d1 leaves four slots, so d2 is skipped. Raising W to 17 fits both. Do not truncate the last word if it changes an instruction.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_pack
python3 -B - <<'PY'
from forge import *
a = Forge()
print(pack(["d1","d2"],9))
a.db.close()
PY
```

Observed on Python 3.12

```text
['d1']
```

## Reading the regression test

Run the budget sweep in experiment.py. Record retrieved IDs before packing and after packing. Identical retrieval with different answer rates localizes the failure to assembly. A larger candidate pool alone cannot fix a four-slot window.

```python
def test_pack(self):
    self.assertEqual(pack(["d1","d2"], 9), ["d1"])
    self.assertEqual(pack(["d1"], 4), [])
```

## Engineering trade-offs and summary

Rank order is cheap. Redundant chunks violate additive value. Penalize near duplicates and test moving the answer to the middle while holding length fixed. In production recount the serialized message with the target tokenizer.

## Independent exercise

At B=6, try costs 6,3,3 and values 7,5,5.

## Interview · Context Engineering

1. What is an atomic chunk?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_pack`?
4. When is greedy suboptimal?
5. Why did d2 vanish?
6. How would you enforce a hard window?
7. At B=6, try costs 6,3,3 and values 7,5,5.

[Answers / 参考答案](Answers.md#a03) · [Primary reading / 原始资料](https://arxiv.org/abs/2307.03172)

[English](A03-Context-Engineering.md) · [简体中文](A03-Context-Engineering.CN.md) · ← [A02-Advanced-RAG](A02-Advanced-RAG.md) · [目录 / Index](README.md) · [A04-Multimodal-Applications](A04-Multimodal-Applications.md) →
