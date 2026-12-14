# Week 05 — Accelerating Transformer on GPU

Transformer GPU 加速 · 09/21–09/25, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 9/21 and 9/23 — GPU acceleration I and II
A Transformer invokes projection GEMMs, attention, normalization and feed-forward operations. Small operators can be dominated by kernel-launch overhead and intermediate memory traffic. Fusion combines operations so intermediate values can stay in registers or shared memory rather than repeatedly accessing global memory. GEMMs require tiling and efficient layouts; layer normalization needs reductions across hidden features.

When optimizing softmax, subtract the row maximum before exponentiation for numerical stability: softmax(x)_i = exp(x_i−m)/Σ_j exp(x_j−m). Fused forward and backward kernels must agree numerically with the unfused reference. Training and inference can favor different layouts, batch sizes and memory policies.

### 9/25 — Recitation 5
Use LightSeq as a case study. Compare baseline versus optimized operations under the same input shape, dtype and device; report warmup, synchronization, latency distribution and maximum error.

**Study check:** measure separate operations versus a fused kernel; explain when fusion can reduce occupancy through register pressure.

## Assigned reading
- LightSeq
- LightSeq2

## Official milestone
HW3 due 9/23

