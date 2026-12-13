# 10 · Latency Throughput and Cost

[English](10-Latency-Throughput-and-Cost.md) · [简体中文](10-Latency-Throughput-and-Cost.CN.md) · [Index](README.md) · [← Benchmark Design](09-Benchmark-Design.md) · [Error Analysis and Regression Testing →](11-Error-Analysis-and-Regression-Testing.md)

## Problem and prerequisites

Latency belongs to a request; throughput belongs to a time window. Goodput counts outcomes satisfying a service objective. Cost per success charges the entire workload including failures to successful completions.

Prerequisite reading · [Benchmark Design](09-Benchmark-Design.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. What should cost per success report with zero successes and positive spend?

## Derivation and worked example

Define a common observation window and choose whether work is counted at arrival or completion. A backlog crossing the boundaries can separate arrival and completion rates. Divide total cost by successful tasks once; averaging per-attempt ratios silently omits failures with no success denominator. Zero successes requires an explicit reporting convention.

In 20 seconds 100 attempts finish and 80 are valid and timely. Raw throughput is 5 per second and goodput is 4. If those 80 count as successes and cost is 12 units, cost per success is .15.

```math
G=N_{valid,ontime}/T,\qquad C_s=C_{total}/N_{success}
```

```math
Q=100/20=5,\quad G=80/20=4,\quad C_s=12/80=0.15
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def service_metrics(total,qualified,seconds,cost):
    return total/seconds,qualified/seconds,cost/qualified

print(service_metrics(100,80,20,12))
```

## Controlled experiment and engineering implications

Tighten the deadline so that only 60 qualify. Raw throughput stays five, goodput falls and cost per qualified result increases. Always publish the deadline definition.

```python
print(service_metrics(100,60,20,12))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_service_metrics_baseline test_examples.WorkedExamples.test_service_metrics_intervention
```

## Interview and independent check

**Independent exercise.** What should cost per success report with zero successes and positive spend?

Why might batching improve throughput while hurting goodput?

[Answer and engineering trade-off](Interview-Answers.md#lesson-10)

[Primary reading](https://arxiv.org/abs/1911.02549)
