# A02 · Advanced RAG

[English](A02-Advanced-RAG.md) · [简体中文](A02-Advanced-RAG.CN.md) · ← [A01-Information-Retrieval](A01-Information-Retrieval.md) · [目录 / Index](README.md) · [A03-Context-Engineering](A03-Context-Engineering.md) →

## Overview and motivation

A runbook says reset and the operator says flush. In retrieval-augmented generation (RAG), no prompt can cite an absent document reliably.

**Prerequisite** · [03-Embedding](../00-Foundations/01-LLM-Fundamentals/03-Embedding.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_alias` and defend a change to the design.

## Mechanism

Keep the original retrieval path for exact identifiers. Run a second search after controlled alias expansion. Merge by document ID, then assemble evidence and restrict the output to a cited span. This extractive generator makes unsupported output easy to detect. A free-text generator needs claim-level entailment checks too.

## Derivation

Raw scores from different retrievers have unrelated scales. Reciprocal rank fusion (RRF) gives one vote per returning list L. Use one-based position r, give missing items zero and add offset k to reduce the advantage of first place. The relative weight of rank one to two is (k+2)/(k+1).

```math
R(d)=\sum_{L:d\in L}\frac{1}{k+r_L(d)}
```

## Worked example

For cache flush the lexical list ties d1 and d4 and puts d1 first. The rewritten cache reset favors d1 outright. With k=60, d1 gets 2/61=0.032787 and d4 gets 2/62=0.032258. For flush alone only the rewrite finds d1, worth 1/61. Read its text and return the ID alongside it.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_alias
python3 -B - <<'PY'
from forge import *
a = Forge()
print(Forge().run("flush"))
a.db.close()
PY
```

Observed on Python 3.12

```text
{'status': 'ok', 'trace': ['search', 'answer'], 'citation': 'd1', 'answer': 'cache reset restart worker'}
```

## Reading the regression test

Follow local and scores separately. The first counter must start empty for every list. If carried across lists, the rewrite inherits lexical votes before ranks are assigned. Inspect both rankings on flush and on cache flush.

```python
def test_alias(self):
    self.assertEqual(retrieve("flush", "blue", False), [])
    self.assertEqual(retrieve("flush", "blue"), ["d1"])
```

## Engineering trade-offs and summary

An alias can erase intent, as with flushing logs. Rerank a bounded candidate pool using the entire query and keep the winning span for audit. A reranker cannot rescue a missing candidate. Correlated lists double count shared mistakes.

## Independent exercise

Compare one first place with two second places at k=60.

## Interview · Advanced RAG

1. Why fuse ranks?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_alias`?
4. When does expansion hurt?
5. Why did flush miss?
6. Where would you rerank?
7. Compare one first place with two second places at k=60.

[Answers / 参考答案](Answers.md#a02) · [Primary reading / 原始资料](https://doi.org/10.1145/1571941.1572114)

[English](A02-Advanced-RAG.md) · [简体中文](A02-Advanced-RAG.CN.md) · ← [A01-Information-Retrieval](A01-Information-Retrieval.md) · [目录 / Index](README.md) · [A03-Context-Engineering](A03-Context-Engineering.md) →
