# 01 · Computer Architecture

[English](01-Computer-Architecture.md) · [简体中文](01-Computer-Architecture.CN.md) · [Index](README.md) · [CPU and Instruction Execution →](02-CPU-and-Instruction-Execution.md)

## Problem and prerequisites

A program's instructions, the cycles they consume, and the clock rate jointly determine execution time. Clock frequency alone cannot compare machines with different instruction mixes. Separate elapsed time from time executing on a CPU.

Prerequisite reading · [Foundations](../../ROADMAP.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. At fixed instruction count, can 20% higher frequency compensate for 25% higher CPI?

## Derivation and worked example

Group instructions by class and sum class count times average cycles in that class. Dividing the sum by instruction count yields aggregate CPI. An optimization that removes cheap instructions can raise average CPI while reducing total cycles. Compare total work and counters over identical input before interpreting either number.

One billion instructions averaging 1.5 cycles at 3 GHz take .5 seconds. Reducing instructions by 20% while doubling cycles per instruction increases time to .8 seconds.

```math
t=IC\cdot CPI/f
```

```math
t_0=10^9(1.5)/(3\times10^9)=0.5\;\mathrm{s},\qquad t_1=0.8\times10^9(3)/(3\times10^9)=0.8\;\mathrm{s}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def cpu_seconds(instructions,cpi,hz):
    return instructions*cpi/hz

print(cpu_seconds(800_000_000,3,3e9))
```

## Controlled experiment and engineering implications

Restore the original instruction mix. Multiplying instructions by cycles per instruction yields cycles; dividing by cycles per second yields seconds. Keep frequency units explicit when comparing counters.

```python
print(cpu_seconds(1e9,1.5,3e9))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_cpu_seconds_baseline test_examples.WorkedExamples.test_cpu_seconds_intervention
```

## Interview and independent check

**Independent exercise.** At fixed instruction count, can 20% higher frequency compensate for 25% higher CPI?

What can invalidate a constant-frequency estimate?

[Answer and engineering trade-off](Interview-Answers.md#lesson-01)

[Primary reading](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
