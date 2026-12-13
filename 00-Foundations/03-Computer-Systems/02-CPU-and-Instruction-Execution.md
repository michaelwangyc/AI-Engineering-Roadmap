# 02 · CPU and Instruction Execution

[English](02-CPU-and-Instruction-Execution.md) · [简体中文](02-CPU-and-Instruction-Execution.CN.md) · [Index](README.md) · [← Computer Architecture](01-Computer-Architecture.md) · [Memory Hierarchy →](03-Memory-Hierarchy.md)

## Problem and prerequisites

Pipelining overlaps stages of different instructions. Latency is the time through all stages for one item; throughput is limited by the slowest stage once the pipeline fills. Dependencies and stalls reduce overlap.

Prerequisite reading · [Computer Architecture](01-Computer-Architecture.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Add a single two-cycle stall after the pipeline fills. How many cycles do eight items require?

## Derivation and worked example

The first result exits after all k stages. With ideal single issue and no stalls, each remaining result exits one cycle later, giving the additive fill term. Branch mispredictions discard partially completed work. Distinguish dependence on a previous result from a resource conflict between independent operations.

With four balanced single-cycle stages, one item takes four cycles. Eight independent items take eleven cycles, versus 32 without overlap. A true data dependency may prevent issuing the next operation each cycle.

```math
C=k+(n-1)
```

```math
C_{serial}=8(4)=32,\qquad C_{pipe}=4+7=11
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def pipeline_cycles(items,stages):
    return stages+items-1 if items else 0

print(pipeline_cycles(8,4))
```

## Controlled experiment and engineering implications

Set the batch to one. Pipeline fill latency now dominates and overlap gives no reduction. Plot the average cycles per item against batch size to expose the asymptote.

```python
print(pipeline_cycles(1,4))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_pipeline_cycles_baseline test_examples.WorkedExamples.test_pipeline_cycles_intervention
```

## Interview and independent check

**Independent exercise.** Add a single two-cycle stall after the pipeline fills. How many cycles do eight items require?

How could two instructions retire per cycle?

[Answer and engineering trade-off](Interview-Answers.md#lesson-02)

[Primary reading](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
