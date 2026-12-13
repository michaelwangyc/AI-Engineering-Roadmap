# 08 · Concurrency and Synchronization

[English](08-Concurrency-and-Synchronization.md) · [简体中文](08-Concurrency-and-Synchronization.CN.md) · [Index](README.md) · [← Processes and Threads](07-Processes-and-Threads.md) · [Asynchronous IO →](09-Asynchronous-IO.md)

## Problem and prerequisites

An increment is a read, computation and write. Interleaving these steps can lose an update even if each individual load and store is atomic. Protect the read-modify-write operation with a lock or an appropriate atomic primitive.

Prerequisite reading · [Processes and Threads](07-Processes-and-Threads.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Would locking only the read protect the increment? Give an explicit violating order.

## Derivation and worked example

Represent each worker's read value separately from shared memory. Once both workers have loaded the old value, later stores cannot recover the missed dependency. A mutex enclosing only the stores does not repair this interleaving. Acquire protection before the read and release it after the store to make the operation serializable.

Two workers read the same zero before either writes. Both compute one and both store one. A serializable execution ends at two. Replay the interleaving deterministically to isolate the race from timing.

```math
x_{final}=x_0+\sum_i\Delta_i
```

```math
r_A=r_B=0,\quad w_A=r_A+1=1,\quad w_B=r_B+1=1
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def replay_increment(events):
    x=0
    local={}
    for worker,op in events:
        if op=='read':
            local[worker]=x
        else:
            x=local[worker]+1
    return x

print(replay_increment([(0,'read'),(1,'read'),(0,'write'),(1,'write')]))
```

## Controlled experiment and engineering implications

Serialize the same operations into two critical sections. The second read now observes the first write. The inputs and number of instructions are unchanged; the happens-before relation differs.

```python
print(replay_increment([(0,'read'),(0,'write'),(1,'read'),(1,'write')]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_replay_increment_baseline test_examples.WorkedExamples.test_replay_increment_intervention
```

## Interview and independent check

**Independent exercise.** Would locking only the read protect the increment? Give an explicit violating order.

When can private accumulators outperform a shared lock?

[Answer and engineering trade-off](Interview-Answers.md#lesson-08)

[Primary reading](https://docs.python.org/3/library/threading.html)
