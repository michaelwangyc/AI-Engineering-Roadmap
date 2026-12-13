# I01 · Computer Systems for AI

[English](I01-Computer-Systems-for-AI.md) · [简体中文](I01-Computer-Systems-for-AI.CN.md) · [Index](README.md) · [I02 →](I02-GPU-Architecture-and-Accelerated-Computing.md)

## Overview and learning objective

Begin with F03's measured traversal and its Roofline model. Given one transformer projection, derive arithmetic intensity at a named memory boundary, predict the limiting resource, then design a measurement that could overturn that prediction. This requires matrix shapes and the distinction between bytes and elements.

Prerequisite reading · [15-Arithmetic-Intensity-and-Roofline](../00-Foundations/03-Computer-Systems/15-Arithmetic-Intensity-and-Roofline.md) · [13-Performance-Measurement-and-Profiling](../00-Foundations/03-Computer-Systems/13-Performance-Measurement-and-Profiling.md)

## Mechanism and data flow

For a matrix product X[M,K]W[K,N], each output entry accumulates K products. Counting a multiply-add as two FLOPs gives approximately 2MKN operations. With cold weights and independent output storage, reading each operand once and writing the output once gives an optimistic traffic floor. Actual movement can exceed it through cache eviction, layout conversion or intermediate tensors. A kernel repeatedly using resident weights needs a different boundary model.

## Derivation and worked example

```math
I=\frac{2MKN}{s(MK+KN+MN)},\qquad P\le\min(P_{peak},I\,BW)
```

At M=1, K=N=1024, FP16 uses s=2 bytes per element. There are 2,097,152 FLOPs and at least 2,101,248 bytes, just under one FLOP per byte. Raising M to 64 reuses the same weights: 134,217,728 FLOPs over 2,359,296 bytes, about 56.9 FLOPs/byte. At a hypothetical ridge of five, this changes which roof is lower. Neither value is a measured device throughput.

## Implementation walkthrough

profile_cpu.py in F03 allocates the same FP64 array for both traversals. A transpose changes strides without copying, and summing each logical row switches the inner access pattern. Check equality of the sums before comparing medians. The Roofline experiment in this chapter reuses F03's roofline function; compare its predicted ceiling with a bandwidth measured on the same memory boundary before treating the gap as actionable.

[F03 CPU traversal](../00-Foundations/03-Computer-Systems/profile_cpu.py) · [Roofline](labs.py)

From the Infra directory, after the setup described in the index, run

```bash
python labs.py
```

## Engineering trade-offs and diagnosis

Prefill exposes a token dimension large enough for weight reuse. Single-request decode often streams large weights for one new token. Batching may improve device utilization while increasing queue delay. Isolate these effects by replaying identical prompts with fixed output lengths. Record cold versus warm state and separate host scheduling from device service. Use F03's row/column traversal to see how two computations with identical arithmetic can have different elapsed times.

## Measure the workload transition

For FP16 square projections with K=N=d, intensity is Md/(2M+d). As M grows, the weight read is amortized and the input/output terms dominate. Solving for the batch size that crosses a ridge R gives M ≥ Rd/(d−2R), provided d>2R. For d=1024 and R=5 the first integer crossing is six. This prediction assumes all three matrices cross the boundary once. In a live decoder the KV scan grows with context, so a projection-only crossing need not predict the end-to-end transition.

```math
M_{cross}=\left\lceil\frac{Rd}{d-2R}\right\rceil=\left\lceil\frac{5120}{1014}\right\rceil=6
```

## Independent exercise and English interview

A batch uses 400 MB and performs 1.2 GFLOP on a device with 50 GB/s bandwidth and 1 TFLOP/s peak. Compute both time bounds and suggest one intervention.

Hold K and N fixed and increase M. Which counter would distinguish reuse from merely better parallel occupancy? Why can measured performance appear above your roof?

[Separate answers](Interview-Answers.md#i01) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf)
