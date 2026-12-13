# 11 · Error Analysis and Regression Testing

[English](11-Error-Analysis-and-Regression-Testing.md) · [简体中文](11-Error-Analysis-and-Regression-Testing.CN.md) · [Index](README.md) · [← Latency Throughput and Cost](10-Latency-Throughput-and-Cost.md) · [Reproducibility →](12-Reproducibility.md)

## Problem and prerequisites

Net score changes can hide regressions. A paired transition table separates stable successes, recovered cases and lost successes. Turn reproducible failure modes into regression cases while keeping an independent assessment set.

Prerequisite reading · [Latency Throughput and Cost](10-Latency-Throughput-and-Cost.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. If all recovered cases are minor but one new regression is critical, should net gain determine release?

## Derivation and worked example

On each task subtract baseline success from candidate success. An unchanged result contributes zero, a repair contributes plus one, and a regression contributes minus one. Grouping the sum by transition gives the formula. For diagnosis also preserve task IDs, failure category and artifact version so a changed outcome can be reproduced.

Among 100 tasks, five failures become successes and four successes break. Net gain is one point, yet four users' cases regressed. Triage by severity and inspect traces with identical prompts.

```math
\Delta=(N_{fixed}-N_{broken})/N
```

```math
\Delta=(5-4)/100=0.01
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def transitions(before,after):
    pairs=list(zip(before,after,strict=True))
    return pairs.count((0,1)),pairs.count((1,0))

print(transitions([0,1,0,1],[1,0,1,1]))
```

## Controlled experiment and engineering implications

Compare a frozen baseline against itself. Both transition counts should be zero. If they differ, investigate nondeterminism, pairing keys or unstable scoring.

```python
print(transitions([1,0,1],[1,0,1]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_transitions_baseline test_examples.WorkedExamples.test_transitions_intervention
```

## Interview and independent check

**Independent exercise.** If all recovered cases are minor but one new regression is critical, should net gain determine release?

Why maintain a holdout after creating regression cases?

[Answer and engineering trade-off](Interview-Answers.md#lesson-11)

[Primary reading](https://scikit-learn.org/stable/modules/model_evaluation.html)
