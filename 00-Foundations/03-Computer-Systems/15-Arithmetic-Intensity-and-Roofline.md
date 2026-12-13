# 15 · Arithmetic Intensity and Roofline

[English](15-Arithmetic-Intensity-and-Roofline.md) · [简体中文](15-Arithmetic-Intensity-and-Roofline.CN.md) · [Index](README.md) · [← Parallel Computing Fundamentals](14-Parallel-Computing-Fundamentals.md) · [Systems Experiment and Interview →](16-Systems-Experiment-and-Interview.md)

## Problem and prerequisites

Arithmetic intensity divides useful arithmetic by bytes moved across a specified memory boundary. Compute throughput and bandwidth each bound performance. Data reuse raises intensity only at boundaries where transfers are actually avoided.

Prerequisite reading · [Parallel Computing Fundamentals](14-Parallel-Computing-Fundamentals.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. If one fused multiply-add is counted as one rather than two FLOPs, what else must change?

## Derivation and worked example

Divide operation count by elapsed time to express performance. Compute capacity bounds it directly. Since transferred bytes per second cannot exceed bandwidth, multiplying bandwidth by operations per byte yields a second bound in the same units. Count fused multiply-adds consistently and state whether bandwidth refers to cache or main memory.

A device capable of 100 GFLOP/s and 20 GB/s has a ridge at 5 FLOP/byte. At 2 FLOP/byte its ceiling is 40 GFLOP/s. A measured 25 GFLOP/s is 62.5% of that ceiling.

```math
P\le\min(P_{peak},I\,BW)
```

```math
I_{ridge}=100/20=5,\quad P\le\min(100,2\times20)=40\;\mathrm{GFLOP/s}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def roofline(peak,bandwidth,intensity):
    return min(peak,bandwidth*intensity)

print(roofline(100,20,2))
```

## Controlled experiment and engineering implications

Increase arithmetic intensity to eight. The bandwidth ceiling rises to 160 GFLOP/s, but the compute ceiling caps the prediction at 100. Additional reuse alone cannot lift this cap.

```python
print(roofline(100,20,8))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_roofline_baseline test_examples.WorkedExamples.test_roofline_intervention
```

## Interview and independent check

**Independent exercise.** If one fused multiply-add is counted as one rather than two FLOPs, what else must change?

Why might tiling improve performance?

[Answer and engineering trade-off](Interview-Answers.md#lesson-15)

[Primary reading](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf)
