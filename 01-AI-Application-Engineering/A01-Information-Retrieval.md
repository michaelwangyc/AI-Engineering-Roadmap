# A01 · Information Retrieval

[English](A01-Information-Retrieval.md) · [简体中文](A01-Information-Retrieval.CN.md) · ← [Index](README.md) · [目录 / Index](README.md) · [A02-Advanced-RAG](A02-Advanced-RAG.md) →

## Overview and motivation

Why does a cache dashboard query return a reset procedure? A retrieval system maps a query to ordered evidence. A common word can hide a useful discriminator.

**Prerequisite** · [03-Embedding](../00-Foundations/01-LLM-Fundamentals/03-Embedding.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_rank` and defend a change to the design.

## Mechanism

Build a posting list from each term to its document IDs. Intersect with the tenant's allowed IDs before computing statistics. Scanning the allowed rows gives the same counts in this tiny collection. Repeating a query term adds no independent evidence here, so count distinct matches once.

## Derivation

For N visible rows and document frequency f, give a term probability (f+1)/(N+1) with one virtual matching row. Taking negative natural log turns a smaller probability into more information. Add one so even a universal term contributes. Sum these dimensionless weights over the intersection of query Q and document D.

```math
s(D,Q)=\sum_{t\in D\cap Q}\left(1+\ln\frac{N+1}{f_t+1}\right)
```

## Worked example

Blue sees d1, d2, d4. For cache dashboard, cache appears twice and dashboard once. Thus d1 gets 1+ln(4/3)=1.28768 and d4 adds 1+ln(2)=1.69315 for 2.98083. Only d4 contains both. The server returns IDs before loading text.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_rank
python3 -B - <<'PY'
from forge import *
a = Forge()
print(retrieve("cache dashboard","blue",False))
a.db.close()
PY
```

Observed on Python 3.12

```text
['d4', 'd1']
```

## Reading the regression test

Compare the posting scan with an inverted index. Insert d5 with the same terms as d1. A new row changes N and document frequencies even for old results. Invalidate cached scores together with the index generation.

```python
def test_rank(self):
    self.assertEqual(retrieve("cache metrics", "blue"), ["d4","d1"])
    self.assertEqual(retrieve("cache", "red"), ["d3"])
```

## Engineering trade-offs and summary

A long document has more opportunities to match. BM25 length normalization helps there. Embedding search can recover paraphrases but adds index refresh and access filtering costs. For ties, choose a stable ID to keep pagination reproducible.

## Independent exercise

Remove dashboard and predict the order.

## Interview · Information Retrieval

1. Why weight rare terms?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_rank`?
4. When would you normalize length?
5. Why does cache return d1?
6. How would you isolate indexes?
7. Remove dashboard and predict the order.

[Answers / 参考答案](Answers.md#a01) · [Primary reading / 原始资料](https://nlp.stanford.edu/IR-book/html/htmledition/inverse-document-frequency-1.html)

[English](A01-Information-Retrieval.md) · [简体中文](A01-Information-Retrieval.CN.md) · ← [Index](README.md) · [目录 / Index](README.md) · [A02-Advanced-RAG](A02-Advanced-RAG.md) →
