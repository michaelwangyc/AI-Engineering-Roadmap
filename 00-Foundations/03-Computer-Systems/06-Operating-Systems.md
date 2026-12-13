# 06 · Operating Systems

[English](06-Operating-Systems.md) · [简体中文](06-Operating-Systems.CN.md) · [Index](README.md) · [← Virtual Memory and Paging](05-Virtual-Memory-and-Paging.md) · [Processes and Threads →](07-Processes-and-Threads.md)

## Problem and prerequisites

An OS multiplexes hardware with scheduling and isolation. A runnable task can spend time waiting for a CPU even when it has no I/O. Decompose response time into service and queueing before attributing slowdown to code.

Prerequisite reading · [Virtual Memory and Paging](05-Virtual-Memory-and-Paging.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. If a second job arrives at 9 ms after an 8 ms first job, compute its waiting time.

## Derivation and worked example

For simultaneous arrivals and a single nonpreemptive server, each job waits for the sum of all earlier service demands. Its completion time is therefore a prefix sum. Real scheduling adds preemption, priority and blocking. To diagnose latency, compare runnable time with on-CPU time and separate sleep intervals from run-queue delay.

On one idle CPU two jobs arrive together and run FIFO for 8 and 2 ms. Responses are 8 and 10 ms. Reversing order gives 2 and 10 ms; mean drops from 9 to 6 while total service stays 10 ms.

```math
R_i=W_i+S_i
```

```math
\bar R_{8,2}=(8+10)/2=9,\qquad \bar R_{2,8}=(2+10)/2=6
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import itertools

def fifo_response(durations):
    return list(itertools.accumulate(durations))

print(fifo_response([8,2]))
```

## Controlled experiment and engineering implications

Reverse arrival order without changing total service demand. Last completion time stays ten, while the first response improves. Distinguish mean response from makespan.

```python
print(fifo_response([2,8]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_fifo_response_baseline test_examples.WorkedExamples.test_fifo_response_intervention
```

## Interview and independent check

**Independent exercise.** If a second job arrives at 9 ms after an 8 ms first job, compute its waiting time.

Why avoid always serving the shortest estimated job?

[Answer and engineering trade-off](Interview-Answers.md#lesson-06)

[Primary reading](https://pages.cs.wisc.edu/~remzi/OSTEP/)
