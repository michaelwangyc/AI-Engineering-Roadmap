# 03 · Memory Hierarchy

[English](03-Memory-Hierarchy.md) · [简体中文](03-Memory-Hierarchy.CN.md) · [Index](README.md) · [← CPU and Instruction Execution](02-CPU-and-Instruction-Execution.md) · [Cache and Memory Access →](04-Cache-and-Memory-Access.md)

## Problem and prerequisites

Small nearby caches reduce common-case access time, while larger distant levels provide capacity. Calculate expected access time using conditional miss probabilities at each level. A miss penalty adds to work already performed.

Prerequisite reading · [CPU and Instruction Execution](02-CPU-and-Instruction-Execution.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. If the L1 miss rate doubles, keep conditional L2 misses fixed and predict the average access latency.

## Derivation and worked example

Use the law of total expectation at each level. All requests pay the first lookup. Only requests that miss it pay the second lookup, and only the joint miss event pays memory. A reported global L2 miss rate already includes the first miss; multiplying it by the first miss rate again undercounts traffic.

An L1 lookup costs 1 ns; 10% proceed to L2 for 5 extra ns. Among those, 20% cost 80 additional ns. The average is 3.1 ns. Only 2% of all accesses reach memory.

```math
T=t_1+m_1(t_2+m_2t_m)
```

```math
T=1+0.1(5+0.2\times80)=3.1\;\mathrm{ns}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def memory_time(l1,miss1,l2,miss2,ram):
    return l1+miss1*(l2+miss2*ram)

print(memory_time(1,.1,5,.2,80))
```

## Controlled experiment and engineering implications

Make every request hit L1. Deeper-level penalties disappear even if DRAM is slow. In a sensitivity analysis, change only one conditional miss rate at a time.

```python
print(memory_time(1,0,5,.2,80))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_memory_time_baseline test_examples.WorkedExamples.test_memory_time_intervention
```

## Interview and independent check

**Independent exercise.** If the L1 miss rate doubles, keep conditional L2 misses fixed and predict the average access latency.

Why might elapsed time per load be lower than this average?

[Answer and engineering trade-off](Interview-Answers.md#lesson-03)

[Primary reading](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
