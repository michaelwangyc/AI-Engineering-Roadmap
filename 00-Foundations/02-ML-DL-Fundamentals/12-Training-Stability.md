# 12 · Training Stability

[English](12-Training-Stability.md) · [简体中文](12-Training-Stability.CN.md) · [Index](README.md) · [← Automatic Differentiation](11-Automatic-Differentiation.md) · [ML Evaluation →](13-ML-Evaluation.md)

## Problem and prerequisites

Repeated Jacobian products can amplify gradients. Global norm clipping rescales the entire gradient when its Euclidean norm exceeds a threshold. It preserves direction and bounds update magnitude under plain SGD.

Prerequisite reading · [Automatic Differentiation](11-Automatic-Differentiation.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Compute the step for [6,8] with the same cap. Does doubling a clipped gradient double SGD movement?

## Derivation and worked example

If the norm exceeds the cap, seek a positive multiplier that makes the new norm equal the cap. Homogeneity of the Euclidean norm gives multiplier cap divided by old norm. Otherwise use one. Elementwise clipping changes components by different factors, so it can rotate the gradient. For adaptive optimizers the eventual parameter step also depends on moment estimates.

A gradient [3,4] has norm 5. With threshold 2, multiply by .4 to get [1.2,1.6]. For learning rate .1 the parameter step has norm .2. Treat the zero vector separately.

```math
g'=g\min(1,c/\|g\|_2)
```

```math
\sqrt{3^2+4^2}=5,\qquad (2/5)[3,4]=[1.2,1.6]
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import math

def clip_gradient(g,limit):
    norm=math.hypot(*g)
    scale=min(1,limit/norm) if norm else 1
    return [x*scale for x in g]

print(clip_gradient([3,4],2))
```

## Controlled experiment and engineering implications

Use an exactly zero gradient. Dividing by its norm without a guard would produce an invalid value. Compare also a gradient already below threshold to confirm that clipping is inactive.

```python
print(clip_gradient([0,0],2))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_clip_gradient_baseline test_examples.WorkedExamples.test_clip_gradient_intervention
```

## Interview and independent check

**Independent exercise.** Compute the step for [6,8] with the same cap. Does doubling a clipped gradient double SGD movement?

When should mixed-precision training unscale gradients?

[Answer and engineering trade-off](Interview-Answers.md#lesson-12)

[Primary reading](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
