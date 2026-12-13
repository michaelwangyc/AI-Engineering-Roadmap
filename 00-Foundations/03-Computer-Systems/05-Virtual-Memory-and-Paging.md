# 05 · Virtual Memory and Paging

[English](05-Virtual-Memory-and-Paging.md) · [简体中文](05-Virtual-Memory-and-Paging.CN.md) · [Index](README.md) · [← Cache and Memory Access](04-Cache-and-Memory-Access.md) · [Operating Systems →](06-Operating-Systems.md)

## Problem and prerequisites

Virtual memory separates a process's addresses from physical frames. Translation divides an address into a page number and an unchanged offset. A translation lookaside buffer caches mappings; a TLB miss can be resolved without disk I/O.

Prerequisite reading · [Cache and Memory Access](04-Cache-and-Memory-Access.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. A 64-entry TLB maps 4 KiB pages. What is ideal reach and why can misses occur below it?

## Derivation and worked example

Euclidean division uniquely identifies the page containing a byte and its offset. Translation substitutes a physical frame number while preserving the offset. Page-table walks read mapping data, whereas a page fault invokes OS handling. Demand-zero allocation and protection faults illustrate why a fault does not imply a disk read.

With 4096-byte pages, virtual address 8205 has page 2 and offset 13. If page 2 maps to frame 7, physical address is 28685. The mapping must also permit the requested access.

```math
a=pS+o,\quad 0\le o<S
```

```math
8205=2(4096)+13,\qquad 7(4096)+13=28685
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def translate(address,page_size,frames):
    page,offset=divmod(address,page_size)
    return frames[page]*page_size+offset

print(translate(8205,4096,{2:7}))
```

## Controlled experiment and engineering implications

Translate the final byte of a page. The offset is 4095; adding one to the virtual address requires a new mapping. Adjacent virtual pages need not have adjacent physical frames.

```python
print(translate(8191,4096,{1:4}))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_translate_baseline test_examples.WorkedExamples.test_translate_intervention
```

## Interview and independent check

**Independent exercise.** A 64-entry TLB maps 4 KiB pages. What is ideal reach and why can misses occur below it?

What does a larger page buy and cost?

[Answer and engineering trade-off](Interview-Answers.md#lesson-05)

[Primary reading](https://docs.kernel.org/mm/page_tables.html)
