# 13 · Performance Measurement and Profiling

[English](13-Performance-Measurement-and-Profiling.md) · [简体中文](13-Performance-Measurement-and-Profiling.CN.md) · [Index](README.md) · [← Storage Systems](12-Storage-Systems.md) · [Parallel Computing Fundamentals →](14-Parallel-Computing-Fundamentals.md)

## Problem and prerequisites

A profile attributes time to components. Improving a measured hotspot changes only its share of total time when all other work stays fixed. Instrumentation can perturb short operations, so amortize overhead and validate end-to-end.

Prerequisite reading · [Storage Systems](12-Storage-Systems.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Given a 60% hotspot, what is the limit as the component becomes arbitrarily fast?

## Derivation and worked example

Normalize original elapsed time to one. The unchanged fraction contributes its old duration and the improved fraction contributes its duration divided by local speedup. Invert their sum to obtain overall speedup. The argument assumes disjoint serial components; overlapping kernels need a critical-path analysis instead.

A kernel takes 60 ms of a 100 ms request. Making it three times faster yields 40+20=60 ms total, a 1.667× speedup. A different bottleneck may dominate after the change.

```math
S=1/[(1-p)+p/s]
```

```math
T_{new}=40+60/3=60\;\mathrm{ms},\qquad S=100/60=5/3
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def overall_speedup(fraction,factor):
    return 1/(1-fraction+fraction/factor)

print(overall_speedup(.6,3))
```

## Controlled experiment and engineering implications

Use a no-op optimization as a control. The predicted speedup is one. A measured change on this control estimates run-to-run noise or workload mismatch.

```python
print(overall_speedup(.6,1))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_overall_speedup_baseline test_examples.WorkedExamples.test_overall_speedup_intervention
```

## Interview and independent check

**Independent exercise.** Given a 60% hotspot, what is the limit as the component becomes arbitrarily fast?

Why can profiler time sums exceed elapsed time?

[Answer and engineering trade-off](Interview-Answers.md#lesson-13)

[Primary reading](https://www.cs.cmu.edu/~18742/papers/Amdahl1967.pdf)
