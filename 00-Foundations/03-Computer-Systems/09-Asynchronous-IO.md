# 09 · Asynchronous IO

[English](09-Asynchronous-IO.md) · [简体中文](09-Asynchronous-IO.CN.md) · [Index](README.md) · [← Concurrency and Synchronization](08-Concurrency-and-Synchronization.md) · [Networking TCP and RPC →](10-Networking-TCP-and-RPC.md)

## Problem and prerequisites

Async tasks can suspend while waiting for I/O, allowing an event loop to run another ready task. Concurrency limits bound in-flight work. A blocking CPU function on the event loop stalls unrelated requests.

Prerequisite reading · [Concurrency and Synchronization](08-Concurrency-and-Synchronization.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. What happens to the model when the number of items rises from nine to ten with three slots?

## Derivation and worked example

Divide the work into complete batches and a possible final partial batch. Even one item in the final batch incurs its full service duration. For unequal durations a ready-slot scheduler can outperform rigid waves. Real asynchronous cancellation may leave native I/O in flight, so releasing a Python task does not by itself prove device capacity is free.

Ten independent equal 4 ms reads issued in waves of three need four waves or 16 ms in an idealized system. Increasing concurrency beyond the device queue can raise tail latency without increasing throughput.

```math
T=\lceil n/k\rceil t
```

```math
T_3=\lceil10/3\rceil(4)=16\;\mathrm{ms},\qquad T_1=10(4)=40\;\mathrm{ms}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import math

def io_waves(items,limit,service):
    return math.ceil(items/limit)*service

print(io_waves(10,3,4))
```

## Controlled experiment and engineering implications

Set the concurrency limit to one. All ten waits serialize. Compare with the three-slot calculation and explain why a real device with finite bandwidth may achieve less overlap.

```python
print(io_waves(10,1,4))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_io_waves_baseline test_examples.WorkedExamples.test_io_waves_intervention
```

## Interview and independent check

**Independent exercise.** What happens to the model when the number of items rises from nine to ten with three slots?

What should happen when a caller cancels?

[Answer and engineering trade-off](Interview-Answers.md#lesson-09)

[Primary reading](https://docs.python.org/3/library/asyncio-task.html)
