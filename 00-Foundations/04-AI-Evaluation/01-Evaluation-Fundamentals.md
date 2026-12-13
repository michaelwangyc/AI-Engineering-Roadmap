# 01 · Evaluation Fundamentals

[English](01-Evaluation-Fundamentals.md) · [简体中文](01-Evaluation-Fundamentals.CN.md) · [Index](README.md) · [Dataset Design and Data Splitting →](02-Dataset-Design-and-Data-Splitting.md)

## Problem and prerequisites

Start with a decision and define the target population and estimand. A sample average estimates expected utility only under the sampling and weighting scheme it represents. A change in task mix can reverse a comparison between systems.

Prerequisite reading · [Foundations](../../ROADMAP.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. How much does expected utility change if difficult-task share grows from 20% to 30%?

## Derivation and worked example

Condition on the task stratum first and compute its mean utility. Then average those conditional means using target traffic shares, whose sum must be one. Over- or under-sampling a stratum can improve precision, but treating the collected sample proportions as deployment proportions changes the estimand.

If routine tasks comprise 80% of traffic and have 95% success while difficult tasks have 50%, expected success is .86. A benchmark balanced by difficulty yields .725 for the same system.

```math
U=\sum_s p_s u_s
```

```math
U=0.8(0.95)+0.2(0.5)=0.86
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def weighted_score(shares,scores):
    return sum(p*x for p,x in zip(shares,scores))

print(weighted_score([.8,.2],[.95,.5]))
```

## Controlled experiment and engineering implications

Freeze stratum scores and change only workload weights. The new score measures a different population. Record both populations whenever benchmark and traffic distributions differ.

```python
print(weighted_score([.5,.5],[.95,.5]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_weighted_score_baseline test_examples.WorkedExamples.test_weighted_score_intervention
```

## Interview and independent check

**Independent exercise.** How much does expected utility change if difficult-task share grows from 20% to 30%?

Which score should support launch?

[Answer and engineering trade-off](Interview-Answers.md#lesson-01)

[Primary reading](https://scikit-learn.org/stable/modules/model_evaluation.html)
