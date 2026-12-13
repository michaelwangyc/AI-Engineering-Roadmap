# 04 · Cache and Memory Access

[English](04-Cache-and-Memory-Access.md) · [简体中文](04-Cache-and-Memory-Access.CN.md) · [Index](README.md) · [← Memory Hierarchy](03-Memory-Hierarchy.md) · [Virtual Memory and Paging →](05-Virtual-Memory-and-Paging.md)

## Problem and prerequisites

A cache line transfers adjacent bytes together. Stride determines how much fetched data an iteration consumes. Distinct touched lines give a compulsory-traffic lower bound under cold-cache assumptions; replacement and prefetch can add traffic.

Prerequisite reading · [Memory Hierarchy](03-Memory-Hierarchy.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Count touched lines for eight 8-byte elements starting at address 8. Assume natural alignment.

## Derivation and worked example

An address maps to the line containing its byte offset. Integer division discards that offset. Count the number of distinct quotients for an access trace; multiplying by line size gives bytes transferred by cold compulsory fills. A set-associative cache can reload the same line, so extending this count to long traces requires modeling eviction.

Eight aligned 8-byte elements occupy one 64-byte line. Reading eight elements 64 bytes apart touches eight lines, fetching 512 bytes for 64 useful bytes. Misalignment can change the count.

```math
\mathrm{line}(a)=\lfloor a/L\rfloor
```

```math
B_{cold}=8\times64=512,\qquad B_{useful}=8\times8=64
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def touched_lines(addresses,line_bytes):
    return len({a//line_bytes for a in addresses})

print(touched_lines(range(0,512,64),64))
```

## Controlled experiment and engineering implications

Hold the element count at eight and reduce stride to eight bytes. Address division now maps all elements to one line. Try starting at offset eight to test a boundary crossing.

```python
print(touched_lines(range(0,64,8),64))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_touched_lines_baseline test_examples.WorkedExamples.test_touched_lines_intervention
```

## Interview and independent check

**Independent exercise.** Count touched lines for eight 8-byte elements starting at address 8. Assume natural alignment.

Does loop tiling always reduce cache misses?

[Answer and engineering trade-off](Interview-Answers.md#lesson-04)

[Primary reading](https://valgrind.org/docs/manual/cg-manual.html)
