# A11 · Application Evaluation

[English](A11-Application-Evaluation.md) · [简体中文](A11-Application-Evaluation.CN.md) · ← [A10-Skills](A10-Skills.md) · [目录 / Index](README.md) · [A12-Application-Security](A12-Application-Security.md) →

## Overview and motivation

A retriever gains three successes on a small fixture. Application evaluation asks whether the right evidence actually reached the final answer and how much uncertainty remains.

**Prerequisite** · [08-AB-Testing-and-Paired-Evaluation](../00-Foundations/04-AI-Evaluation/08-AB-Testing-and-Paired-Evaluation.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_evaluation` and defend a change to the design.

## Mechanism

Freeze query and gold ID pairs. Score retrieval only on seven answerable cases. A hit in the first two earns recall credit. For one relevant document the ideal discounted gain is one, so a hit at rank r earns 1/log₂(1+r) and a miss zero. Score abstention separately in the eight-case task metric. Pair both runs by query.

## Derivation

Drop ties. Under an independent symmetric null each of n disagreements favors either system with probability one half. There are two extreme assignments when all wins point one way and n is positive. Divide by the number of equally likely assignments to obtain the two-sided sign-test probability for that case.

```math
P(X=0\ \text{or}\ X=n)=\frac{\binom n0+\binom nn}{2^n}=2^{1-n}
```

## Worked example

Four lexical hits at rank one give 4/7=0.5714 for both Recall@2 and nDCG@2. The unknown query is correctly refused. Expansion raises task success from 5/8 to 8/8. Five ties leave three wins, so p=2/8=0.25. Inspect the alias dictionary before claiming generalization.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_evaluation
python3 -B - <<'PY'
from forge import *
a = Forge()
print(__import__("experiment").sign_p(3,0))
a.db.close()
PY
```

Observed on Python 3.12

```text
0.25
```

## Reading the regression test

Reconstruct the paired table before reading the p-value. Five cases are correct under both conditions, three improve, none regress and none fail twice. A regression and a win could cancel in an average while affecting different users.

```python
def test_evaluation(self):
    from experiment import CASES, sign_p
    for query,gold in CASES:
        self.assertEqual(self.a.run(query).get("citation"),gold)
    self.assertEqual(sign_p(3,0),.25)
```

## Engineering trade-offs and summary

Flush and purge share the same intent. Their dependence weakens the independent-trial assumption. Split by intent before tuning and bootstrap whole groups. Track latency alongside quality to avoid silently buying gains.

## Independent exercise

Move a single rank-one hit to rank two. What is lost?

## Interview · Application Evaluation

1. Why pair queries?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_evaluation`?
4. Why separate abstention?
5. Why is perfect fixture accuracy weak evidence?
6. How would you build a holdout?
7. Move a single rank-one hit to rank two. What is lost?

[Answers / 参考答案](Answers.md#a11) · [Primary reading / 原始资料](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html)

[English](A11-Application-Evaluation.md) · [简体中文](A11-Application-Evaluation.CN.md) · ← [A10-Skills](A10-Skills.md) · [目录 / Index](README.md) · [A12-Application-Security](A12-Application-Security.md) →
