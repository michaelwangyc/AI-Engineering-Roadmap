# 05 · Task Success Metrics

[English](05-Task-Success-Metrics.md) · [简体中文](05-Task-Success-Metrics.CN.md) · [Index](README.md) · [← Language Model Evaluation](04-Language-Model-Evaluation.md) · [Statistical Significance →](06-Statistical-Significance.md)

## Problem and prerequisites

A task succeeds only if all required conditions hold. Score user-visible outcomes and include failures, timeouts and invalid outputs in the denominator. For workflows, repeated attempts can inflate request counts without increasing completed tasks.

Prerequisite reading · [Language Model Evaluation](04-Language-Model-Evaluation.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. If two retries eventually succeed for one user task, what is the denominator?

## Derivation and worked example

Represent each acceptance rule by a Boolean variable per task. The product of these indicators is one only when all are one. Average that product across original task IDs. Multiplying the average pass rates of the separate rules instead assumes independence, which often fails because malformed outputs can also be incorrect.

Three outputs are all correct, but one has invalid schema and another is late. Only one satisfies the contract. Reporting correctness on parsed outputs alone hides two failure modes.

```math
S=n^{-1}\sum_i\mathbf1[valid_i\land correct_i\land ontime_i]
```

```math
S=(1+0+0)/3=1/3
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import statistics

def task_success(rows):
    return statistics.mean(all(row) for row in rows)

print(task_success([(1,1,1),(0,1,1),(1,1,0)]))
```

## Controlled experiment and engineering implications

Repair only the invalid and late fields. Count success again, and compare with averaging the three component pass rates. A conjunctive contract requires the joint event.

```python
print(task_success([(1,1,1)]*3))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_task_success_baseline test_examples.WorkedExamples.test_task_success_intervention
```

## Interview and independent check

**Independent exercise.** If two retries eventually succeed for one user task, what is the denominator?

How would you diagnose a lower success rate?

[Answer and engineering trade-off](Interview-Answers.md#lesson-05)

[Primary reading](https://arxiv.org/abs/2211.09110)
