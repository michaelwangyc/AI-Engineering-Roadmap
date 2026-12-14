# A05 · Tool Calling

[English](A05-Tool-Calling.md) · [简体中文](A05-Tool-Calling.CN.md) · ← [A04-Multimodal-Applications](A04-Multimodal-Applications.md) · [目录 / Index](README.md) · [A06-Model-Context-Protocol](A06-Model-Context-Protocol.md) →

## Overview and motivation

A model proposes a real document ID from another workspace. Tool calling separates a proposed operation from the host decision to execute it.

**Prerequisite** · [05-Task-Success-Metrics](../00-Foundations/04-AI-Evaluation/05-Task-Success-Metrics.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_schema` and defend a change to the design.

## Mechanism

Decode into a typed object, reject extra properties and select an operation from a closed registry. A schema constrains shape. Resolve identity from the host, check resource ownership and require the selected ID to be in the current evidence pack. Log the decision before crossing a write boundary.

## Derivation

Measure the conditional funnel. Of n proposals, s have valid shape, a of those are authorized and e of those execute correctly. Adjacent counts cancel when multiplying the conditional rates. This needs no independence assumption. Report empty stages as undefined.

```math
P(E)=\frac{s}{n}\frac{a}{s}\frac{e}{a}=\frac{e}{n}
```

## Worked example

Try four proposals for disk. An empty object fails shape, d3 fails ownership, d4 is visible but outside context and d2 succeeds. With s=3, a=1, e=1, multiply 3/4 by 1/3 by 1 to get 1/4. A schema-only dashboard would show 75%.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_schema
python3 -B - <<'PY'
from forge import *
a = Forge()
print(Forge().run("disk",proposal={"doc":"d4"}))
a.db.close()
PY
```

Observed on Python 3.12

```text
{'status': 'denied', 'trace': ['search']}
```

## Reading the regression test

Trace the exception boundary. A missing property fails before the document dictionary is accessed. A structurally correct foreign ID fails later. Collapse both errors at the external interface while counting failure categories internally.

```python
def test_schema(self):
    for args in ({}, {"doc":1}, {"doc":"d1","role":"admin"}, None):
        with self.assertRaises(ValueError):
            validate(args, "blue")
    with self.assertRaises(PermissionError):
        validate({"doc":"d3"}, "blue")
```

## Engineering trade-offs and summary

Constrained decoding reduces syntax errors. It cannot infer tenant policy. Keep retries for repairable syntax separate from permission denials, and redact denied identifiers in external responses.

## Independent exercise

Add a second valid d2 to the four proposals. Recompute.

## Interview · Tool Calling

1. Why separate syntax and authority?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_schema`?
4. When is retry safe?
5. Why reject visible d4?
6. Where should policy live?
7. Add a second valid d2 to the four proposals. Recompute.

[Answers / 参考答案](Answers.md#a05) · [Primary reading / 原始资料](https://json-schema.org/draft/2020-12/json-schema-validation)

[English](A05-Tool-Calling.md) · [简体中文](A05-Tool-Calling.CN.md) · ← [A04-Multimodal-Applications](A04-Multimodal-Applications.md) · [目录 / Index](README.md) · [A06-Model-Context-Protocol](A06-Model-Context-Protocol.md) →
