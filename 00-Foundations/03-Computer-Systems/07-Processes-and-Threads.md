# 07 · Processes and Threads

[English](07-Processes-and-Threads.md) · [简体中文](07-Processes-and-Threads.CN.md) · [Index](README.md) · [← Operating Systems](06-Operating-Systems.md) · [Concurrency and Synchronization →](08-Concurrency-and-Synchronization.md)

## Problem and prerequisites

Processes normally have distinct virtual address spaces. Threads share process memory while retaining separate stacks and scheduling state. Sharing makes coordination cheap but requires explicit ownership of mutable state.

Prerequisite reading · [Operating Systems](06-Operating-Systems.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Two workers write separate 4 KiB pages of an initially shared mapping. Approximate added payload under copy-on-write.

## Derivation and worked example

Count shared pages once and private pages once per worker. Copy-on-write initially lets related processes share physical pages, but a write forces a private copy at page granularity. Sharing a large model's read-only weights may therefore cost less than summing virtual sizes suggests. Temporary per-request tensors still scale with concurrency.

Four workers each need 5 MiB private and read one shared 100 MiB table. An idealized threaded footprint is 120 MiB. Four fully copied processes use 420 MiB; read-only shared mappings can narrow the gap.

```math
M_{threads}=M_{shared}+nM_{private}
```

```math
M_{shared}=100+4(5)=120\;\mathrm{MiB},\quad M_{copies}=4(100+5)=420\;\mathrm{MiB}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def resident_model(shared,private,workers):
    return shared+private*workers

print(resident_model(100,5,4))
```

## Controlled experiment and engineering implications

Reduce workers to one. The shared component stays fixed while private allocations shrink. For real processes, use proportional set size to test the sharing assumption.

```python
print(resident_model(100,5,1))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_resident_model_baseline test_examples.WorkedExamples.test_resident_model_intervention
```

## Interview and independent check

**Independent exercise.** Two workers write separate 4 KiB pages of an initially shared mapping. Approximate added payload under copy-on-write.

Why can summing process RSS overcount memory?

[Answer and engineering trade-off](Interview-Answers.md#lesson-07)

[Primary reading](https://docs.kernel.org/filesystems/proc.html)
