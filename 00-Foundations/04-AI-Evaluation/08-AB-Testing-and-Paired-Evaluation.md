# 08 · AB Testing and Paired Evaluation

[English](08-AB-Testing-and-Paired-Evaluation.md) · [简体中文](08-AB-Testing-and-Paired-Evaluation.CN.md) · [Index](README.md) · [← Confidence Intervals](07-Confidence-Intervals.md) · [Benchmark Design →](09-Benchmark-Design.md)

## Problem and prerequisites

Randomization balances confounders in expectation. In offline paired evaluation both systems see the same tasks, allowing difficulty effects to cancel in per-task differences. Online experiments should randomize at a unit that limits interference.

Prerequisite reading · [Confidence Intervals](07-Confidence-Intervals.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Can user-level assignment still create interference?

## Derivation and worked example

Apply subtraction before estimating uncertainty. The variance of a difference equals the two marginal variances minus twice their covariance. Positively correlated task difficulty can therefore improve precision in paired comparisons. If treatment changes which tasks are observed, match or account for missing outcomes before interpreting the comparison.

On four tasks A scores [1,0,0,1] and B scores [1,1,0,1]. Differences [0,1,0,0] average .25. Only one pair changes; inspect discordant pairs before claiming broad improvement.

```math
\hat\Delta=n^{-1}\sum_i(B_i-A_i)
```

```math
\hat\Delta=(0+1+0+0)/4=0.25
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import statistics

def paired_delta(a,b):
    return statistics.mean(y-x for x,y in zip(a,b,strict=True))

print(paired_delta([1,0,0,1],[1,1,0,1]))
```

## Controlled experiment and engineering implications

Construct two discordant tasks with opposite outcomes. Mean change is zero despite changes on every task. A paired table preserves this information.

```python
print(paired_delta([1,0],[0,1]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_paired_delta_baseline test_examples.WorkedExamples.test_paired_delta_intervention
```

## Interview and independent check

**Independent exercise.** Can user-level assignment still create interference?

What if B times out more often?

[Answer and engineering trade-off](Interview-Answers.md#lesson-08)

[Primary reading](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
