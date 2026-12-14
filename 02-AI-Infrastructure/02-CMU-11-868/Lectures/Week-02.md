# Week 02 — GPU acceleration, frameworks and autodiff

GPU 加速、深度学习框架和自动微分 · 08/31–09/04, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 8/31 — GPU acceleration
Global memory access is expensive relative to register or shared-memory reuse. Coalescing lets adjacent lanes access adjacent addresses. Tiling matrix multiplication cooperatively loads submatrices into shared memory, then reuses them to compute several products. Synchronize before consuming a shared tile and before overwriting it.

Arithmetic intensity is FLOPs divided by bytes moved. A roofline estimate is attainable throughput ≤ min(peak compute, bandwidth × intensity). Distinguish memory-bound kernels from compute-bound kernels; increasing thread count alone will not fix bandwidth saturation.

### 9/2 — Frameworks and automatic differentiation
A tensor stores data plus shape and strides. An operation creates a graph node, records parents and supplies a local gradient rule. Reverse-mode AD traverses dependencies in reverse topological order and accumulates contributions to shared inputs. For z = xy + x, dz/dx = y + 1 and dz/dy = x.

### 9/4 — Recitation 2
Trace MiniTorch tensor indexing, broadcasting, operator dispatch and backpropagation; check gradients with finite differences. Explain why non-contiguous layouts and broadcast dimensions require careful stride handling.

**Study check:** compare naive and tiled GEMM correctness and timing; implement a tiny reverse-mode graph with a shared parent.

## Assigned reading
- Programming Massively Parallel Processors, chapters 5–6
- TensorFlow, automatic differentiation survey, differentiable programming (official syllabus)

## Official milestone
HW1 due 9/2; HW2 recitation

