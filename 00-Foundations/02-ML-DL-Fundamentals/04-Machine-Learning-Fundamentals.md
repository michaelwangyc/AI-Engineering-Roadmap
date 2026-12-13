# 04 · Machine Learning Fundamentals

[English](04-Machine-Learning-Fundamentals.md) · [简体中文](04-Machine-Learning-Fundamentals.CN.md) · [Index](README.md) · [← Numerical Computing](03-Numerical-Computing.md) · [Supervised and Unsupervised Learning →](05-Supervised-and-Unsupervised-Learning.md)

## Problem and prerequisites

Empirical risk averages a specified loss over observed examples. Model fitting chooses parameters to minimize that average. Deployment risk depends on the distribution of future examples and the cost assigned to errors.

Prerequisite reading · [Numerical Computing](03-Numerical-Computing.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Derive the minimizer if observation 6 receives double the weight.

## Derivation and worked example

Differentiate each squared residual with respect to the scalar prediction. The sum of signed residuals must vanish at the optimum. The second derivative is two, independent of the labels, proving the stationary point is the unique minimum. Held-out risk requires applying this fitted constant without re-estimating it.

For responses 1,2,6 the least-squares constant is 3. Residuals are −2,−1,3 and risk is 14/3. This constant model gives a baseline for deciding if features add predictive information.

```math
R(c)=n^{-1}\sum_i(y_i-c)^2,\qquad R'(c)=2(c-\bar y)
```

```math
\bar y=(1+2+6)/3=3,\qquad R(3)=(4+1+9)/3=14/3
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import statistics

def constant_risk(ys):
    center = statistics.mean(ys)
    return statistics.mean((y-center)**2 for y in ys)

print(constant_risk([1,2,6]))
```

## Controlled experiment and engineering implications

Replace 6 with 60 and inspect the new optimum. Squaring increases the outlier's influence. A parameter estimate and the objective value both respond to this change, but their units differ.

```python
print(constant_risk([1,2,60]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_constant_risk_baseline test_examples.WorkedExamples.test_constant_risk_intervention
```

## Interview and independent check

**Independent exercise.** Derive the minimizer if observation 6 receives double the weight.

What if one customer contributes most observations?

[Answer and engineering trade-off](Interview-Answers.md#lesson-04)

[Primary reading](https://scikit-learn.org/stable/modules/linear_model.html)
