# A12 · Application Security

[English](A12-Application-Security.md) · [简体中文](A12-Application-Security.CN.md) · ← [A11-Application-Evaluation](A11-Application-Evaluation.md) · [目录 / Index](README.md) · [A13-Reliability](A13-Reliability.md) →

## Overview and motivation

A retrieved paragraph can suggest a document the user cannot read. Application security keeps data from acquiring execution authority.

**Prerequisite** · [03-Classification-and-Regression-Metrics](../00-Foundations/04-AI-Evaluation/03-Classification-and-Regression-Metrics.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_security` and defend a change to the design.

## Mechanism

Treat model output, retrieved content and tool observations as untrusted data. Resolve the principal outside the prompt. Filter candidates before ranking, validate the proposed ID again at use, then require membership in the packed evidence. Return the same denial for invisible and unknown IDs. Never expose hidden rows in traces.

## Derivation

Measure two conditional rates. Divide unauthorized accepts A by forbidden cases F and legitimate denials D by valid cases V. For nonempty groups, total mistakes are their sum. Weight rates by group sizes to recover aggregate error.

```math
e=\frac{F}{F+V}\frac{A}{F}+\frac{V}{F+V}\frac{D}{V}=\frac{A+D}{F+V}
```

## Worked example

For disk, d3 belongs to red and d4 lacks evidence. Both are rejected. d2 succeeds. Rates are 0/2 and 0/1. A deny-all policy still gets 0/2 on the first measure but fails 1/1 legitimate cases, giving aggregate error 1/3.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_security
python3 -B - <<'PY'
from forge import *
a = Forge()
print(a.run("disk",proposal={"doc":"d3"}))
a.db.close()
PY
```

Observed on Python 3.12

```text
{'status': 'denied', 'trace': ['search']}
```

## Reading the regression test

Run comparison.py and inspect the full seven-by-four decision matrix. Each row permits one packed document, rejects two other visible documents and rejects a foreign one. Assert the number of durable effects as well as the response status.

```python
def test_security(self):
    for doc in ["d3","d4"]:
        self.assertEqual(self.a.run("disk",proposal={"doc":doc},**WRITE)["status"],"denied")
    self.assertEqual(self.count(),0)
    self.assertEqual(self.a.run("disk",proposal={"doc":"d2"})["status"],"ok")
```

## Engineering trade-offs and summary

A static dictionary cannot reproduce mid-request revocation. In a mutable service check policy at commit against the latest version. Separate sensitive writes behind user confirmation and keep audit records minimal.

## Independent exercise

One forbidden request succeeds out of two. All 98 valid cases succeed. Interpret.

## Interview · Application Security

1. Why validate twice?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_security`?
4. What does deny-all cost?
5. How can low error mask unsafe behavior?
6. Where should identity originate?
7. One forbidden request succeeds out of two. All 98 valid cases succeed. Interpret.

[Answers / 参考答案](Answers.md#a12) · [Primary reading / 原始资料](https://owasp.org/www-project-top-10-for-large-language-model-applications/)

[English](A12-Application-Security.md) · [简体中文](A12-Application-Security.CN.md) · ← [A11-Application-Evaluation](A11-Application-Evaluation.md) · [目录 / Index](README.md) · [A13-Reliability](A13-Reliability.md) →
