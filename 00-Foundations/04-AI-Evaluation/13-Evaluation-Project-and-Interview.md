# 13 · Evaluation Project and Interview

[English](13-Evaluation-Project-and-Interview.md) · [简体中文](13-Evaluation-Project-and-Interview.CN.md) · [Index](README.md) · [← Reproducibility](12-Reproducibility.md)

## Problem and prerequisites

Build a release decision from paired task outcomes, an operating budget and a latency requirement. State thresholds before examining results. A candidate can improve average quality yet fail an operational gate on its target workload.

Prerequisite reading · [Reproducibility](12-Reproducibility.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. A candidate improves mean quality but violates the agreed latency threshold. What should the report contain?

## Derivation and worked example

First write a per-task acceptance predicate. Apply it independently to both candidates, then compare paired results and inspect every change. Two systems with the same aggregate utility may have different acceptable deployment populations. A launch decision also needs the uncertainty of the comparison and an owner for each regression.

For three correct responses at 80,110,90 ms and a 100 ms deadline, useful success is 2/3. A candidate at 95,95,95 ms with one wrong response also reaches 2/3. Different failure modes warrant separate investigation.

```math
U=\sum_i\mathbf1[correct_i\land latency_i\le D]/n
```

```math
U_A=(1+0+1)/3=2/3,\qquad U_B=(1+1+0)/3=2/3
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import statistics

def qualified_rate(correct,latencies,deadline):
    return statistics.mean(ok and t<=deadline for ok,t in zip(correct,latencies,strict=True))

print(qualified_rate([1,1,1],[80,110,90],100))
```

## Controlled experiment and engineering implications

Use the equally scored candidate from the worked example. Tag correctness and deadline failures independently. A release decision with separate reliability and latency constraints can distinguish them.

```python
print(qualified_rate([1,1,0],[95,95,95],100))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_qualified_rate_baseline test_examples.WorkedExamples.test_qualified_rate_intervention
```

## Interview and independent check

**Independent exercise.** A candidate improves mean quality but violates the agreed latency threshold. What should the report contain?

Is a tie sufficient for release?

[Answer and engineering trade-off](Interview-Answers.md#lesson-13)

[Primary reading](https://arxiv.org/abs/2211.09110)

## End-to-end lab

[paired_experiment.py](paired_experiment.py) · [Results / 实测结果](Results.md)

```bash
python3 paired_experiment.py
```
