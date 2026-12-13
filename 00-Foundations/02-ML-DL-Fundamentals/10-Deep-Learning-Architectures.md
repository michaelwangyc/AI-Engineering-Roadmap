# 10 · Deep Learning Architectures

[English](10-Deep-Learning-Architectures.md) · [简体中文](10-Deep-Learning-Architectures.CN.md) · [Index](README.md) · [← Neural Networks and Backpropagation](09-Neural-Networks-and-Backpropagation.md) · [Automatic Differentiation →](11-Automatic-Differentiation.md)

## Problem and prerequisites

Convolution shares a local filter across positions. Reuse reduces parameter count and gives translation equivariance away from boundaries. Stacking layers expands receptive field. Attention instead permits direct interaction across visible positions with input-dependent weights.

Prerequisite reading · [Neural Networks and Backpropagation](09-Neural-Networks-and-Backpropagation.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. For kernel width three and two stacked stride-one layers, derive the final receptive field and output size for ten inputs.

## Derivation and worked example

For valid correlation of width k, the last window starts at input index n−k. There are n−k+1 outputs and k learned coefficients independent of sequence length. Two stride-one width-two filters use a three-element receptive field. A dense layer with unrelated weights at every location loses that sharing and usually needs more observations to estimate its parameters.

For signal [1,3,6,10] and filter [−1,1], valid cross-correlation returns differences [2,3,4]. Applying it again gives [1,1]. Each second-layer output depends on three original samples.

```math
y_i=\sum_{j=0}^{k-1}w_j x_{i+j}
```

```math
[3-1,6-3,10-6]=[2,3,4],\qquad[3-2,4-3]=[1,1]
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def correlate(xs, weights):
    return [sum(a*b for a,b in zip(xs[i:],weights)) for i in range(len(xs)-len(weights)+1)]

print(correlate(correlate([1,3,6,10],[-1,1]),[-1,1]))
```

## Controlled experiment and engineering implications

Add ten to every input. A difference filter has zero coefficient sum, so every output stays fixed. This invariance is a property of these weights, not a property of every convolution.

```python
print(correlate([11,13,16,20],[-1,1]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_correlate_baseline test_examples.WorkedExamples.test_correlate_intervention
```

## Interview and independent check

**Independent exercise.** For kernel width three and two stacked stride-one layers, derive the final receptive field and output size for ten inputs.

Why can a boundary token behave differently?

[Answer and engineering trade-off](Interview-Answers.md#lesson-10)

[Primary reading](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html)
