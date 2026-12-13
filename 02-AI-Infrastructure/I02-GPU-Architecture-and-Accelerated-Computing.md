# I02 · GPU Architecture and Accelerated Computing

[English](I02-GPU-Architecture-and-Accelerated-Computing.md) · [简体中文](I02-GPU-Architecture-and-Accelerated-Computing.CN.md) · [Index](README.md) · [← I01](I01-Computer-Systems-for-AI.md) · [I03 →](I03-CUDA-and-GPU-Programming.md)

## Overview and learning objective

Map a matrix tile to threads, warps and streaming multiprocessors (SMs). Predict memory transactions for an aligned warp and distinguish latency hiding from reducing traffic. Carry forward I01's boundary-specific byte count.

Prerequisite reading · [04-Cache-and-Memory-Access](../00-Foundations/03-Computer-Systems/04-Cache-and-Memory-Access.md) · [14-Parallel-Computing-Fundamentals](../00-Foundations/03-Computer-Systems/14-Parallel-Computing-Fundamentals.md)

## Mechanism and data flow

An SM schedules ready warps while other warps wait. SIMT issues a common instruction with lane masks. Divergent branches can require multiple masked paths; a branch whose predicate is uniform across the warp need not split it. Registers are private state, shared memory is block-scoped and HBM is device memory. Tensor Cores execute supported matrix instructions when shape, layout and precision requirements permit. Merely changing dtype does not establish that such instructions ran.

## Derivation and worked example

```math
N_{sector}=\left|\left\{\lfloor a_i/32\rfloor:0\le i<32\right\}\right|
```

For 32 active lanes reading four aligned bytes each, addresses 0,4,…,124 occupy four 32-byte sectors. With stride 128 bytes, each lane touches a different sector and the model counts 32 sectors for the same 128 useful bytes. This models a warp instruction, not the number of physical HBM transactions after cache effects. Check a base offset of four: the contiguous case now spans five sectors.

## Implementation walkthrough

Trace sectors(stride) into F03's touched_lines. It counts distinct integer quotients of byte addresses divided by sector size. The exercise assumes an aligned base, full warp and four-byte loads. Try half the lanes active or a base offset. Separate transaction efficiency from occupancy: an efficient warp can still spend time waiting if few other warps are ready.

[Warp sector experiment](labs.py)

From the Infra directory, after the setup described in the index, run

```bash
python labs.py
```

## Engineering trade-offs and diagnosis

Resident blocks are jointly limited by available registers, shared memory, warps and block slots. Occupancy is active warps divided by the architectural maximum. A higher value may hide latency, but forcing a lower register limit can spill into memory. For multi-GPU work distinguish PCIe host/device links, peer NVLink links and NVSwitch fabrics. Use topology and actual peer-access support before assigning bandwidth to a device pair.

## Occupancy is a resource budget

Assume an illustrative SM supports 64 resident warps, 65,536 32-bit registers, 64 KiB shared memory and at least eight blocks. A 256-thread block uses eight warps; at 32 registers per thread it consumes 8192 registers. If it also uses 20 KiB of shared memory, residency is the minimum of 8 warp-limited, 8 register-limited and 3 shared-memory-limited blocks. That gives 24/64 = 37.5% theoretical occupancy. Allocation granularity and device-specific caps must be checked on the actual GPU. Try halving shared memory before hypothesizing a speedup.

```math
B_{res}=\min(\lfloor64/8\rfloor,\lfloor65536/8192\rfloor,\lfloor64/20\rfloor)=3
```

## Independent exercise and English interview

Compare FP16 and BF16 for an activation with occasional large values. Which measurement would justify lower precision?

If an SM has 64 KiB available shared memory, how many blocks using 20 KiB each can reside by this constraint? Is that enough to predict throughput?

[Separate answers](Interview-Answers.md#i02) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) · [CUDA programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/)
