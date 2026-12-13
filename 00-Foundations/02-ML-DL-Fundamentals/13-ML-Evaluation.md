# 13 · ML Evaluation

[English](13-ML-Evaluation.md) · [简体中文](13-ML-Evaluation.CN.md) · [Index](README.md) · [← Training Stability](12-Training-Stability.md) · [Implementation Experiments and Interview →](14-Implementation-Experiments-and-Interview.md)

## Problem and prerequisites

Validation selects configurations and test data estimate performance after selection. When groups share a subject, random row splitting may let subject identity cross the split. Compute loss per independent unit if the decision concerns new subjects.

Prerequisite reading · [Training Stability](12-Training-Stability.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. A third user supplies two incorrect outcomes. Compute request and user accuracy for the original nine-plus-one example.

## Derivation and worked example

Choose a user uniformly and then a request uniformly within that user. Expanding this sampling procedure gives a mean of user means. Choosing a request uniformly from the pooled table instead samples users proportional to their request counts. The distinction affects both point estimates and bootstrap resampling units.

One user has nine correct predictions and another has one wrong prediction. Request accuracy is .9 while average user accuracy is .5. Both are meaningful for different deployment populations.

```math
R_{\mathrm{macro}}=G^{-1}\sum_g n_g^{-1}\sum_i \ell_{gi}
```

```math
A_{request}=9/(9+1)=0.9,\qquad A_{user}=(9/9+0/1)/2=0.5
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import statistics

def user_accuracy(groups):
    return statistics.mean(statistics.mean(values) for values in groups)

print(user_accuracy([[1]*9,[0]]))
```

## Controlled experiment and engineering implications

Remove eight repeated successes from the dominant user. Macro accuracy stays fixed although request accuracy changes. This is a direct test of the aggregation unit.

```python
print(user_accuracy([[1],[0]]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_user_accuracy_baseline test_examples.WorkedExamples.test_user_accuracy_intervention
```

## Interview and independent check

**Independent exercise.** A third user supplies two incorrect outcomes. Compute request and user accuracy for the original nine-plus-one example.

Can you tune the threshold on the final test set?

[Answer and engineering trade-off](Interview-Answers.md#lesson-13)

[Primary reading](https://scikit-learn.org/stable/modules/cross_validation.html)
