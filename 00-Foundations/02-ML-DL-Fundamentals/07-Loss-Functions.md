# 07 · Loss Functions

[English](07-Loss-Functions.md) · [简体中文](07-Loss-Functions.CN.md) · [Index](README.md) · [← Generalization Bias and Variance](06-Generalization-Bias-and-Variance.md) · [Optimization and Gradient Descent →](08-Optimization-and-Gradient-Descent.md)

## Problem and prerequisites

A loss specifies the prediction elicited by optimization. Squared loss gives large residuals high influence. Absolute loss uses a bounded slope and is minimized by a median. The relevant choice depends on the cost of underprediction and overprediction.

Prerequisite reading · [Generalization Bias and Variance](06-Generalization-Bias-and-Variance.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. For [0,9], which constants minimize absolute loss? Is the optimum unique?

## Derivation and worked example

Away from observations the derivative of absolute loss counts targets below the estimate minus targets above it. Moving the estimate toward the side with more observations reduces loss. At a median the subgradient contains zero. Contrast this count-based balancing condition with squared loss, which balances signed magnitudes.

For observations 0,0,9 the mean is 3 and the median 0. Total absolute error at 3 is 12, versus 9 at zero. Moving the estimate slightly above zero worsens two residuals while improving only one.

```math
L_1(c)=\sum_i |y_i-c|,\qquad \partial L_1(c)=\sum_i\partial |c-y_i|
```

```math
L_1(3)=3+3+6=12,\qquad L_1(0)=0+0+9=9
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def absolute_loss(values, estimate):
    return sum(abs(y-estimate) for y in values)

print(absolute_loss([0,0,9],3))
```

## Controlled experiment and engineering implications

Compare the median and mean on exactly the same observations. Changing a target to a more extreme positive value keeps the median fixed. Explain how that affects the two fitted predictors.

```python
print(absolute_loss([0,0,9],0))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_absolute_loss_baseline test_examples.WorkedExamples.test_absolute_loss_intervention
```

## Interview and independent check

**Independent exercise.** For [0,9], which constants minimize absolute loss? Is the optimum unique?

Why might Huber loss help with noisy labels?

[Answer and engineering trade-off](Interview-Answers.md#lesson-07)

[Primary reading](https://docs.pytorch.org/docs/stable/generated/torch.nn.L1Loss.html)
