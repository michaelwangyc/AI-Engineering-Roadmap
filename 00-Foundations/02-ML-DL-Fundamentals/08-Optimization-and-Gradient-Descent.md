# 08 · Optimization and Gradient Descent

[English](08-Optimization-and-Gradient-Descent.md) · [简体中文](08-Optimization-and-Gradient-Descent.CN.md) · [Index](README.md) · [← Loss Functions](07-Loss-Functions.md) · [Neural Networks and Backpropagation →](09-Neural-Networks-and-Backpropagation.md)

## Problem and prerequisites

Gradient descent moves opposite the derivative using a step size. On a quadratic the gradient magnitude scales with curvature. Stability therefore depends on learning rate times curvature. In multiple dimensions the steepest curvature constrains a common step size.

Prerequisite reading · [Loss Functions](07-Loss-Functions.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Find a rate yielding alternating iterates with distance halved each step for curvature four.

## Derivation and worked example

Substitute the derivative of the quadratic into the descent update and factor out the old weight. Repeating the step raises the same multiplier to the iteration count. A negative multiplier makes the parameters cross the minimum each step; only its magnitude determines whether the distance shrinks. For a general objective curvature is local and may change along the path.

With a=4, learning rate .25 reaches zero in one step. At .6 the multiplier is −1.4, so a start of one reaches 1.96 after two steps and diverges with alternating signs.

```math
L(w)=aw^2/2,\quad w_{t+1}=(1-\eta a)w_t
```

```math
w_2=(1-0.6\times4)^2w_0=(-1.4)^2=1.96
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def descent(w, curvature, rate, steps):
    for _ in range(steps):
        w -= rate*curvature*w
    return w

print(descent(1,4,.6,2))
```

## Controlled experiment and engineering implications

Try the boundary rate .5. The magnitude stays one and the sign oscillates. A stopping rule monitoring only consecutive objective values could incorrectly declare convergence.

```python
print(descent(1,4,.5,2))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_descent_baseline test_examples.WorkedExamples.test_descent_intervention
```

## Interview and independent check

**Independent exercise.** Find a rate yielding alternating iterates with distance halved each step for curvature four.

Which learning rates make this quadratic converge?

[Answer and engineering trade-off](Interview-Answers.md#lesson-08)

[Primary reading](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html)
