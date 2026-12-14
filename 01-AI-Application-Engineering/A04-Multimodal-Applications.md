# A04 · Multimodal Applications

[English](A04-Multimodal-Applications.md) · [简体中文](A04-Multimodal-Applications.CN.md) · ← [A03-Context-Engineering](A03-Context-Engineering.md) · [目录 / Index](README.md) · [A05-Tool-Calling](A05-Tool-Calling.md) →

## Overview and motivation

A status panel contains a light but no searchable text. A multimodal application needs a reproducible bridge from pixels to evidence.

**Prerequisite** · [01-Linear-Algebra](../00-Foundations/02-ML-DL-Fundamentals/01-Linear-Algebra.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_pixels` and defend a change to the design.

## Mechanism

Decode a known crop into a two by two grayscale raster. Validate the four row-major unsigned samples before computing a label. Append only that label to the search query. Keep the original crop coordinates for a production citation. The label is an observation and grants no authority.

## Derivation

Mean pooling projects four brightness values onto a constant vector. Divide by four to keep the 0 to 255 scale. Multiplying both sides of the threshold comparison by four avoids rounding. Accumulate in a wide integer to avoid uint8 overflow.

```math
a=\mathbf{1}\left[\frac{1}{4}\sum_{i=1}^{4}p_i\ge128\right]=\mathbf{1}\left[\sum_i p_i\ge512\right]
```

## Worked example

Four 127s sum to 508. The normal label yields no match. Raising each by one gives 512 and produces alert, retrieving d2. The discontinuity is a policy choice. Sweep lighting before trusting this trigger.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_pixels
python3 -B - <<'PY'
from forge import *
a = Forge()
print(Forge().run("",pixels=[128]*4))
a.db.close()
PY
```

Observed on Python 3.12

```text
{'status': 'ok', 'trace': ['search', 'answer'], 'citation': 'd2', 'answer': 'disk alert rotate logs'}
```

## Reading the regression test

Replace one 128 with 127. The mean falls by only 0.25 yet the query changes completely. In a two-threshold design, send borderline crops to a human and report how many require review alongside classification error.

```python
def test_pixels(self):
    self.assertEqual(image_label([128]*4), "alert")
    self.assertEqual(image_label([127]*4), "normal")
    with self.assertRaises(ValueError):
        image_label([True]*4)
    self.assertEqual(self.a.run("", pixels=[200]*4)["citation"], "d2")
```

## Engineering trade-offs and summary

Pooling loses location. OCR can recover labels and patch embeddings preserve local features at higher cost. Compare paired crops under blur and rotation. Route uncertain crops to review before any write.

## Independent exercise

Compare [255,255,0,0] with its reversal.

## Interview · Multimodal Applications

1. What does pooling discard?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_pixels`?
4. When is OCR preferable?
5. Why can bright pixels yield normal?
6. How would you preserve provenance?
7. Compare [255,255,0,0] with its reversal.

[Answers / 参考答案](Answers.md#a04) · [Primary reading / 原始资料](https://arxiv.org/abs/2010.11929)

[English](A04-Multimodal-Applications.md) · [简体中文](A04-Multimodal-Applications.CN.md) · ← [A03-Context-Engineering](A03-Context-Engineering.md) · [目录 / Index](README.md) · [A05-Tool-Calling](A05-Tool-Calling.md) →
