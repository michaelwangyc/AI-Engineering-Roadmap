# 11 · Distributed Systems Fundamentals

[English](11-Distributed-Systems-Fundamentals.md) · [简体中文](11-Distributed-Systems-Fundamentals.CN.md) · [Index](README.md) · [← Networking TCP and RPC](10-Networking-TCP-and-RPC.md) · [Storage Systems →](12-Storage-Systems.md)

## Problem and prerequisites

Replication improves availability but replicas may observe different versions. Quorum intersection is a counting property. It can support consistency when coupled with version ordering and a suitable protocol.

Prerequisite reading · [Networking TCP and RPC](10-Networking-TCP-and-RPC.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. With five replicas and write quorum four, how many unavailable nodes can a write tolerate?

## Derivation and worked example

Use inclusion–exclusion. The size of the union of read and write sets is at most the number of replicas. Rearranging gives the smallest possible intersection. A node in the intersection must return an appropriate version for this to help the reader. Acknowledgment before durable storage changes the failure assumptions.

With five replicas, a write acknowledged by three and a read from three share at least one replica. A read from two can miss every member of the write set. Handling concurrent writes requires additional ordering rules.

```math
\lvert R\cap W\rvert\ge\max(0,r+w-n)
```

```math
|R\cap W|=|R|+|W|-|R\cup W|\ge3+3-5=1
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def minimum_overlap(n,reads,writes):
    return max(0,reads+writes-n)

print(minimum_overlap(5,3,3))
```

## Controlled experiment and engineering implications

Reduce the read quorum by one. Construct disjoint sets by assigning replicas 1–3 to the write and 4–5 to the read. This witnesses that the bound is tight.

```python
print(minimum_overlap(5,2,3))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_minimum_overlap_baseline test_examples.WorkedExamples.test_minimum_overlap_intervention
```

## Interview and independent check

**Independent exercise.** With five replicas and write quorum four, how many unavailable nodes can a write tolerate?

Does an overlapping quorum alone prove linearizability?

[Answer and engineering trade-off](Interview-Answers.md#lesson-11)

[Primary reading](https://www.cs.sfu.ca/~vaughan/teaching/401/papers/gifford79.pdf)
