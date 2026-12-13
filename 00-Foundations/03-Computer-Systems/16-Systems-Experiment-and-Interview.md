# 16 · Systems Experiment and Interview

[English](16-Systems-Experiment-and-Interview.md) · [简体中文](16-Systems-Experiment-and-Interview.CN.md) · [Index](README.md) · [← Arithmetic Intensity and Roofline](15-Arithmetic-Intensity-and-Roofline.md)

## Problem and prerequisites

Combine a serial latency budget with measured component timings. Use a controlled model first to predict what must change, then design a workload that can falsify the prediction. Distinguish an analytical upper bound from measured hardware throughput.

Prerequisite reading · [Arithmetic Intensity and Roofline](15-Arithmetic-Intensity-and-Roofline.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Design an experiment to distinguish a bandwidth limit from excess serial overhead.

## Derivation and worked example

Convert work at each resource into seconds using its own capacity. Perfect overlap can hide the shorter service demand but cannot hide the longer one. Add only overhead known to be serial with both. If the observed latency exceeds this bound, possible causes include poor utilization or extra work; the gap alone does not identify which.

A stage performs 2 billion FLOPs, moves 100 MB and has 3 ms serial overhead. At 100 GFLOP/s and 10 GB/s the two resource bounds are 20 and 10 ms. Ideal stage time including overhead is at least 23 ms.

```math
T\ge\max(F/P,B/W)+T_{serial}
```

```math
T\ge\max(2\times10^9/10^{11},10^8/10^{10})+0.003=0.023\;\mathrm{s}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def stage_bound(flops,bytes_moved,peak,bw,overhead):
    return max(flops/peak,bytes_moved/bw)+overhead

print(stage_bound(2e9,1e8,1e11,1e10,.003))
```

## Controlled experiment and engineering implications

Double peak compute. Compute and bandwidth lower bounds now meet at ten milliseconds. Predict what happens if compute doubles again while bytes and bandwidth stay fixed.

```python
print(stage_bound(2e9,1e8,2e11,1e10,.003))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_stage_bound_baseline test_examples.WorkedExamples.test_stage_bound_intervention
```

## Interview and independent check

**Independent exercise.** Design an experiment to distinguish a bandwidth limit from excess serial overhead.

How would you disprove the model with a trace?

[Answer and engineering trade-off](Interview-Answers.md#lesson-16)

[Primary reading](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf)

## End-to-end lab

[profile_cpu.py](profile_cpu.py) · [Results / 实测结果](Results.md)

```bash
python3 profile_cpu.py
```
