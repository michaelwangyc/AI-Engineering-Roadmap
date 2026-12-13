# 06 · Generalization Bias and Variance

[English](06-Generalization-Bias-and-Variance.md) · [简体中文](06-Generalization-Bias-and-Variance.CN.md) · [Index](README.md) · [← Supervised and Unsupervised Learning](05-Supervised-and-Unsupervised-Learning.md) · [Loss Functions →](07-Loss-Functions.md)

## Problem and prerequisites

A fitted predictor is random across training sets. At a fixed input, expand squared error around the average prediction. The cross term vanishes because deviations from that average sum to zero. Independent zero-mean outcome noise adds irreducible variance.

Prerequisite reading · [Supervised and Unsupervised Learning](05-Supervised-and-Unsupervised-Learning.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. With predictions [1,5] and truth 3, estimate both contributions. Can low bias coexist with poor prediction?

## Derivation and worked example

Write prediction error as deviation from the fitted-model mean plus deviation of that mean from the truth. Squaring gives two squares and twice their product. The second factor of the product is constant across training sets and the first has mean zero. This decomposition concerns repeated fitting at the same input, not variation across different input difficulties.

Two equally likely models predict 2 and 4 when the true conditional mean is 4. Mean prediction is 3, squared bias 1 and variance 1. Direct average squared error is 2.

```math
\mathbb E[(\hat f-f)^2]=(\mathbb E[\hat f]-f)^2+\mathrm{Var}(\hat f)
```

```math
\bar f=3,\quad (3-4)^2=1,\quad [(2-3)^2+(4-3)^2]/2=1
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import statistics

def bias_variance(predictions, truth):
    return (statistics.mean(predictions)-truth)**2 + statistics.pvariance(predictions)

print(bias_variance([2,4],4))
```

## Controlled experiment and engineering implications

Collapse both predictors to 3. The bias is unchanged and the variance vanishes. This isolates how an ensemble could help if its prediction errors are imperfectly correlated.

```python
print(bias_variance([3,3],4))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_bias_variance_baseline test_examples.WorkedExamples.test_bias_variance_intervention
```

## Interview and independent check

**Independent exercise.** With predictions [1,5] and truth 3, estimate both contributions. Can low bias coexist with poor prediction?

What does repeated training on one fixed dataset measure?

[Answer and engineering trade-off](Interview-Answers.md#lesson-06)

[Primary reading](https://scikit-learn.org/stable/auto_examples/ensemble/plot_bias_variance.html)
