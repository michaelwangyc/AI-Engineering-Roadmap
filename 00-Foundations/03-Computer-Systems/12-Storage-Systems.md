# 12 · Storage Systems

[English](12-Storage-Systems.md) · [简体中文](12-Storage-Systems.CN.md) · [Index](README.md) · [← Distributed Systems Fundamentals](11-Distributed-Systems-Fundamentals.md) · [Performance Measurement and Profiling →](13-Performance-Measurement-and-Profiling.md)

## Problem and prerequisites

Block devices transfer data in units larger than many application records. Read amplification measures physical bytes read per useful byte. Layout and locality matter when many short examples are sampled during training.

Prerequisite reading · [Distributed Systems Fundamentals](11-Distributed-Systems-Fundamentals.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. If a single 128-byte record straddles two cold blocks, what is amplification?

## Derivation and worked example

Specify the storage layer before counting bytes. An application read, filesystem read and physical device read can have different lengths. Divide bytes fetched at the chosen layer by payload the application actually consumes. Sequential prefetch may improve latency while increasing measured amplification if many prefetched bytes go unused.

A cold 128-byte record within a 4096-byte block incurs 32× amplification. Reading 16 neighboring records from the same cached block amortizes it to 2×. Crossing block boundaries changes the calculation.

```math
A=B_{physical}/B_{useful}
```

```math
A_{one}=4096/128=32,\qquad A_{packed}=4096/(16\times128)=2
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def read_amplification(blocks,block_bytes,records,record_bytes):
    return blocks*block_bytes/(records*record_bytes)

print(read_amplification(1,4096,16,128))
```

## Controlled experiment and engineering implications

Disable locality by consuming one record per loaded block. Useful bytes fall but physical bytes per block stay fixed. Warm caches would invalidate the cold-read assumption.

```python
print(read_amplification(1,4096,1,128))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_read_amplification_baseline test_examples.WorkedExamples.test_read_amplification_intervention
```

## Interview and independent check

**Independent exercise.** If a single 128-byte record straddles two cold blocks, what is amplification?

How would you test whether packing records helps?

[Answer and engineering trade-off](Interview-Answers.md#lesson-12)

[Primary reading](https://pages.cs.wisc.edu/~remzi/OSTEP/)
