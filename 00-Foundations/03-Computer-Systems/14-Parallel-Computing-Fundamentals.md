# 14 · Parallel Computing Fundamentals

[English](14-Parallel-Computing-Fundamentals.md) · [简体中文](14-Parallel-Computing-Fundamentals.CN.md) · [Index](README.md) · [← Performance Measurement and Profiling](13-Performance-Measurement-and-Profiling.md) · [Arithmetic Intensity and Roofline →](15-Arithmetic-Intensity-and-Roofline.md)

## Problem and prerequisites

Work is the sum of operations in a computation graph. Span is the longest dependency chain. More workers can reduce the work per worker but cannot shorten true dependencies without changing the algorithm.

Prerequisite reading · [Performance Measurement and Profiling](13-Performance-Measurement-and-Profiling.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Can eight workers accelerate the eight-leaf reduction beyond three steps?

## Derivation and worked example

Each of p workers can retire at most one unit operation per step, which gives the work bound. Every operation along a dependency chain must wait for the previous one, giving the span bound. Both constraints apply simultaneously. Taking their maximum is a lower bound; communication, synchronization and load imbalance can increase time.

Summing eight numbers using a balanced binary tree needs seven additions and three layers. Four workers need at least three unit steps, attained with four, two, then one addition. A serial chain needs seven steps.

```math
T_p\ge\max(W/p,D)
```

```math
W=4+2+1=7,\quad D=3,\quad T_4\ge\max(7/4,3)=3
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def reduction_stages(n):
    stages=[]
    while n>1:
        stages.append(n//2)
        n=(n+1)//2
    return stages

print(reduction_stages(8))
```

## Controlled experiment and engineering implications

Try seven leaves. Carry an unpaired item into the next level. Compare total additions with n−1 and confirm that non-power-of-two inputs still terminate.

```python
print(reduction_stages(7))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_reduction_stages_baseline test_examples.WorkedExamples.test_reduction_stages_intervention
```

## Interview and independent check

**Independent exercise.** Can eight workers accelerate the eight-leaf reduction beyond three steps?

Why can parallel reduction change floating-point results?

[Answer and engineering trade-off](Interview-Answers.md#lesson-14)

[Primary reading](https://cilk.mit.edu/)
