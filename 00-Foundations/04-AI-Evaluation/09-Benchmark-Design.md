# 09 · Benchmark Design

[English](09-Benchmark-Design.md) · [简体中文](09-Benchmark-Design.CN.md) · [Index](README.md) · [← AB Testing and Paired Evaluation](08-AB-Testing-and-Paired-Evaluation.md) · [Latency Throughput and Cost →](10-Latency-Throughput-and-Cost.md)

## Problem and prerequisites

A benchmark needs a workload distribution, scoring contract and resource budget. Fixed prompt counts do not imply comparable work when lengths differ. Stratify by conditions that change cost and report the aggregation weights.

Prerequisite reading · [AB Testing and Paired Evaluation](08-AB-Testing-and-Paired-Evaluation.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Would the average of two groups' p95 equal pooled p95?

## Derivation and worked example

Start with total elapsed service across requests in one stratum, equal to its count times its mean. Sum those totals before dividing by the total count. A percentile cannot generally be combined using the same arithmetic: aggregate the raw observations or compatible histograms. Define cold start, warm-up and concurrency for timing benchmarks.

Nine short requests take 10 ms each and one long request takes 100 ms. Request-average latency is 19 ms while the equal-stratum mean is 55 ms. Freeze weights before comparing implementations.

```math
\bar t=\sum_h n_h\bar t_h/\sum_h n_h
```

```math
\bar t=(9\times10+1\times100)/10=19\;\mathrm{ms}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def benchmark_mean(counts,means):
    return sum(n*m for n,m in zip(counts,means))/sum(counts)

print(benchmark_mean([9,1],[10,100]))
```

## Controlled experiment and engineering implications

Equalize stratum counts. The average shifts although neither implementation changed. Distinguish this composition effect from a latency regression.

```python
print(benchmark_mean([1,1],[10,100]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_benchmark_mean_baseline test_examples.WorkedExamples.test_benchmark_mean_intervention
```

## Interview and independent check

**Independent exercise.** Would the average of two groups' p95 equal pooled p95?

What makes a synthetic benchmark transferable?

[Answer and engineering trade-off](Interview-Answers.md#lesson-09)

[Primary reading](https://arxiv.org/abs/1911.02549)
