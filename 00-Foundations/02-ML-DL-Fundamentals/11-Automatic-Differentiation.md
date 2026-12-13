# 11 · Automatic Differentiation

[English](11-Automatic-Differentiation.md) · [简体中文](11-Automatic-Differentiation.CN.md) · [Index](README.md) · [← Deep Learning Architectures](10-Deep-Learning-Architectures.md) · [Training Stability →](12-Training-Stability.md)

## Problem and prerequisites

Forward-mode automatic differentiation propagates a primal value and its directional derivative through each primitive. The product rule yields a pair update. One pass gives one input direction; reverse mode is efficient for a scalar loss with many parameters.

Prerequisite reading · [Deep Learning Architectures](10-Deep-Learning-Architectures.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Seed the tangent at zero. Explain why the result says nothing about whether the gradient itself is zero.

## Derivation and worked example

Represent a value perturbed along an input direction by its constant and first-order terms. Multiplying two such expansions yields one constant, two first-order products and a second-order term. Discarding the second-order term gives exactly the dual multiplication rule. The tangent can be a vector direction even though this lab uses one scalar.

Seed x=3 with tangent 1. Squaring yields (9,6), multiplying by x yields (27,27). Seeding tangent 2 doubles the derivative while leaving the primal value unchanged.

```math
(a,\dot a)(b,\dot b)=(ab,a\dot b+b\dot a)
```

```math
(3,1)^2=(9,6),\qquad (9,6)(3,1)=(27,9+18)=(27,27)
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def dual_product(a,b):
    x,dx=a
    y,dy=b
    return x*y, x*dy+y*dx

print(dual_product(dual_product((3,1),(3,1)),(3,1)))
```

## Controlled experiment and engineering implications

Double the tangent seed. The primal stays 27 and the tangent becomes 54. Directional derivatives are linear in the seed even for a nonlinear primal function.

```python
print(dual_product(dual_product((3,2),(3,2)),(3,2)))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_dual_product_baseline test_examples.WorkedExamples.test_dual_product_intervention
```

## Interview and independent check

**Independent exercise.** Seed the tangent at zero. Explain why the result says nothing about whether the gradient itself is zero.

How does this differ from finite differences?

[Answer and engineering trade-off](Interview-Answers.md#lesson-11)

[Primary reading](https://docs.pytorch.org/tutorials/intermediate/forward_ad_usage.html)
