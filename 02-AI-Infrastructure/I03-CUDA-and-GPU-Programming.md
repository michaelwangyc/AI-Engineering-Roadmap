# I03 · CUDA and GPU Programming

[English](I03-CUDA-and-GPU-Programming.md) · [简体中文](I03-CUDA-and-GPU-Programming.CN.md) · [Index](README.md) · [← I02](I02-GPU-Architecture-and-Accelerated-Computing.md) · [I04 →](I04-PyTorch-Internals-and-AI-Compiler.md)

## Overview and learning objective

Implement two CUDA C++ matrix kernels for arbitrary positive M, K and N, then defend every synchronization point. First reproduce edge behavior with the CPU tile reference. The project contains an executable CUDA comparison for a supported host.

Prerequisite reading · [08-Concurrency-and-Synchronization](../00-Foundations/03-Computer-Systems/08-Concurrency-and-Synchronization.md)

## Mechanism and data flow

In the naive kernel each grid block owns a rectangle of output C. Thread (x,y) computes one row-column dot product. The tiled kernel instead loads one tile of A and B into shared memory cooperatively. Every thread contributes a load. A block barrier establishes visibility before the inner product and a second barrier prevents fast warps overwriting tiles still in use. A divergent early return before the barrier can leave other threads waiting.

## Derivation and worked example

```math
C_{ij}=\sum_{u=0}^{\lceil K/T\rceil-1}\sum_{v=0}^{T-1}A_{i,uT+v}B_{uT+v,j}
```

For M=67, K=35, N=53 and T=16, the grid has 5 row blocks and 4 column blocks. K has three tiles; the last has three valid columns of A and rows of B. Zero-fill the other thirteen entries in each affected row or column. Only valid output positions store results. One full K tile performs 2T³ FLOPs after loading 2T² FP32 values, ideally T/4 FLOPs per input byte before output traffic.

## Implementation walkthrough

Compare the CPU reference's three tile loops with blockIdx and the K-loop in gemm.cu. The CPU array slice shrinks at a boundary, whereas CUDA still executes the full block and masks invalid loads. Both implement the same zero-extended sum. Reproduce the odd-shape CPU oracle first; on CUDA use the executable's naive and tiled variants and repeat across input sizes before comparing speed.

[CUDA GEMM](../06-Projects/GPU-Kernel-Lab/gemm.cu) · [CPU oracle](../06-Projects/GPU-Kernel-Lab/reference.py)

From the Infra directory, after the setup described in the index, run

```bash
python -m unittest -v test_infra.InfraTests.test_irregular_tiles
```

## Engineering trade-offs and diagnosis

Reduction similarly combines local partials, then synchronizes at the appropriate scope. Coalescing concerns cross-lane addresses for each instruction. Shared-memory bank conflicts and register pressure can erase theoretical reuse gains. CUDA streams order submitted work; independent streams overlap only when dependencies and resources allow. Use events on the measured stream and wait for completion. Nsight Systems identifies host gaps, while Nsight Compute can test register, occupancy and memory hypotheses. The source times warmed kernels separately from transfers.

## From block reduction to streams

For a power-of-two reduction, first write one input or the additive identity per thread into shared memory. After a barrier, the lower half adds the upper half, followed by a barrier reached by all threads. Halve the active range until lane zero owns the block sum. A second launch reduces block sums or a controlled atomic combines them. A grid-wide dependency cannot be implemented by a block barrier. For a copy/compute pipeline, double buffer input regions and record an event after each consumer before the producer reuses that region. Overlap requires suitable copy engines, memory type and independent buffers.

```math
W=128+64+32+16+8+4+2+1=255,\qquad D=\log_2 256=8
```

## Independent exercise and English interview

For T=16, how many bytes of shared storage do the two FP32 tiles require? Could a 32-wide tile always be better?

Change K to 1 and then 33. Which loads must become zero and why can a correct tiled kernel still lose to the naive version?

[Separate answers](Interview-Answers.md#i03) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
