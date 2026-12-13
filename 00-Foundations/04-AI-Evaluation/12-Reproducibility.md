# 12 · Reproducibility

[English](12-Reproducibility.md) · [简体中文](12-Reproducibility.CN.md) · [Index](README.md) · [← Error Analysis and Regression Testing](11-Error-Analysis-and-Regression-Testing.md) · [Evaluation Project and Interview →](13-Evaluation-Project-and-Interview.md)

## Problem and prerequisites

A reproducible evaluation fixes inputs, scoring rules and configuration, records stochastic sources and preserves raw outcomes. A seed controls only a specific generator. Stable input order and explicit versioning make paired comparisons auditable.

Prerequisite reading · [Error Analysis and Regression Testing](11-Error-Analysis-and-Regression-Testing.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Two result files contain identical task IDs but different scorer versions. Is pairing enough?

## Derivation and worked example

A result table is a mapping from a stable task key to observations. Check that key sets agree before comparing rows. Then compare labels or numeric values with a justified tolerance. Store missingness explicitly. Filling absent observations with zero changes both sample composition and measured changes without preserving the reason.

Two runs with the same mean .5 can have per-task outcomes [1,0] and [0,1]. Their means agree although every task changed. Store stable IDs and compare aligned outcomes as well as aggregates.

```math
\bar x=\sum_i x_i/n
```

```math
\bar x_A=\bar x_B=1/2,\qquad \sum_i\mathbf1[A_i\ne B_i]=2
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def disagreements(first,second):
    if first.keys()!=second.keys():
        raise ValueError('task sets differ')
    return sum(value!=second[key] for key,value in first.items())

print(disagreements({'a':1,'b':0},{'b':1,'a':0}))
```

## Controlled experiment and engineering implications

Permute row order while preserving task IDs and scores. An ID-aligned comparison remains identical. A position-based comparison can falsely report regressions.

```python
print(disagreements({'a':1,'b':0},{'b':0,'a':1}))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_disagreements_baseline test_examples.WorkedExamples.test_disagreements_intervention
```

## Interview and independent check

**Independent exercise.** Two result files contain identical task IDs but different scorer versions. Is pairing enough?

Why might identical seeds still give different results?

[Answer and engineering trade-off](Interview-Answers.md#lesson-12)

[Primary reading](https://docs.pytorch.org/docs/stable/notes/randomness.html)
