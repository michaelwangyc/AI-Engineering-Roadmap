# Week 06 — TPU, JAX, Pallas and Splash Attention

TPU、JAX、Pallas 与 Splash Attention · 09/28–10/02, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 9/28 — TPU and JAX
TPUs specialize in large tensor computations; matrix units, on-chip memory and data movement determine efficient execution. JAX transformations include grad (differentiation), jit (compilation), vmap (vectorization), and sharding APIs. Shape, dtype and placement affect compilation and performance; first-call compilation should not be counted as steady-state execution.

### 9/30 — Pallas and Splash Attention
Pallas provides a way to express tiled accelerator kernels from JAX. A block specification describes which slice of an array a program handles. Attention efficiency improves when tiles stay close to the compute units and unnecessary score-matrix materialization is avoided. Splash Attention uses specialized blockwise computation and supports structured masks.

### 10/2 — Recitation 6
Compare JAX eager and compiled execution; use block_until_ready() before timing. Inspect placement and sharding, and test a simple blocked kernel against a JAX reference.

**Study check:** explain compilation versus execution latency; describe how tiling affects high-bandwidth memory traffic.

## Assigned reading
Refer to the official course page.

## Official milestone
Project proposal due 9/30

