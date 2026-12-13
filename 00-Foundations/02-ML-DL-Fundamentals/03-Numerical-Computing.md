# 03 · Numerical Computing

[English](03-Numerical-Computing.md) · [简体中文](03-Numerical-Computing.CN.md) · [Index](README.md) · [← Probability and Statistics](02-Probability-and-Statistics.md) · [Machine Learning Fundamentals →](04-Machine-Learning-Fundamentals.md)

## Problem and prerequisites

Floating-point spacing grows with magnitude. Algebraically equivalent expressions can behave differently when large positive exponents overflow. A shared shift cancels in normalized exponentials.

Prerequisite reading · [Probability and Statistics](02-Probability-and-Statistics.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. For [0,−1000], distinguish underflow in a negligible term from overflow in a dominant term. How should an empty input be represented?

## Derivation and worked example

Factor the largest exponential out of the sum before taking the logarithm. Its logarithm contributes the maximum as an additive term. At least one remaining exponential equals one, so the denominator is positive for any nonempty finite vector. Very small terms can underflow after shifting, but the dominant contribution survives.

For [1000,1000], both shifted terms equal one. The log partition is 1000.693147. Subtracting the maximum bounds every exponent by one for finite inputs.

```math
\log\sum_i e^{x_i}=m+\log\sum_i e^{x_i-m},\quad m=\max_i x_i
```

```math
\log(e^{1000}+e^{1000})=\log(e^{1000}(1+1))=1000+\log 2
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import math

def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x-m) for x in xs))

print(logsumexp([1000,1000]))
```

## Controlled experiment and engineering implications

Translate the input down by 2000. The naive exponentials underflow to zero, yet the shifted sum remains two. Verify translation equivariance of the log partition as an invariant.

```python
print(logsumexp([-1000,-1000])+1000)
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_logsumexp_baseline test_examples.WorkedExamples.test_logsumexp_intervention
```

## Interview and independent check

**Independent exercise.** For [0,−1000], distinguish underflow in a negligible term from overflow in a dominant term. How should an empty input be represented?

How does an all-masked row change the derivation?

[Answer and engineering trade-off](Interview-Answers.md#lesson-03)

[Primary reading](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html)
