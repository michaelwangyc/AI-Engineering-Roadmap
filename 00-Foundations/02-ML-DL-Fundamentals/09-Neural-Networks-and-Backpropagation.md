# 09 · Neural Networks and Backpropagation

[English](09-Neural-Networks-and-Backpropagation.md) · [简体中文](09-Neural-Networks-and-Backpropagation.CN.md) · [Index](README.md) · [← Optimization and Gradient Descent](08-Optimization-and-Gradient-Descent.md) · [Deep Learning Architectures →](10-Deep-Learning-Architectures.md)

## Problem and prerequisites

A shared parameter can influence loss through several paths. Backpropagation sums the chain-rule contributions from every use. For a batch, the loss reduction controls the scale of the gradient passed to the optimizer.

Prerequisite reading · [Optimization and Gradient Descent](08-Optimization-and-Gradient-Descent.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Replace x by zero. Predict the gradient for every w and explain the information content of this training example.

## Derivation and worked example

Label the two uses of the weight as independent variables temporarily. The partial derivatives with respect to the outer and inner copies are respectively the hidden value and outer weight times input. Tying the copies constrains them to move together, so their derivatives add. Accumulation is essential when an embedding row is reused in a sequence.

With w=3 and x=2, h=6 and y=18. Differentiating just the final use gives 6. Including the inner use contributes another 6. A central difference that perturbs the shared parameter checks both paths.

```math
h=wx,\quad y=wh,\quad \partial y/\partial w=h+w x
```

```math
\frac{d}{dw}[w(wx)]=(wx)+w(x)=6+6=12
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def shared_derivative(w,x,h=.0001):
    def forward(v):
        return v*(v*x)
    return (forward(w+h)-forward(w-h))/(2*h)

print(shared_derivative(3,2))
```

## Controlled experiment and engineering implications

Negate the weight. The forward value is unchanged but its derivative changes sign. Test both signs to detect implementations that accidentally use an absolute value in the backward pass.

```python
print(shared_derivative(-3,2))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_shared_derivative_baseline test_examples.WorkedExamples.test_shared_derivative_intervention
```

## Interview and independent check

**Independent exercise.** Replace x by zero. Predict the gradient for every w and explain the information content of this training example.

What if one parameter use is detached?

[Answer and engineering trade-off](Interview-Answers.md#lesson-09)

[Primary reading](https://doi.org/10.1038/323533a0)
