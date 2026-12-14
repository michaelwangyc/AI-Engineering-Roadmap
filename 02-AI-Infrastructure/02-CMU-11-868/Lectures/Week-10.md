# Week 10 — Quantization

模型量化 · 10/26–10/30, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 10/26 — Quantization I
Uniform affine quantization maps a real value x to q = clip(round(x/s)+z, q_min, q_max), then reconstructs x̂ = s(q−z). Scale s and zero point z may be defined per tensor, channel or group. Quantization introduces rounding and clipping errors. Outliers make a single scale less effective; mixed-precision schemes treat exceptional features differently.

### 10/28 — Quantization II
GPTQ performs post-training weight quantization with second-order information to compensate for reconstruction error. Quantized storage can reduce memory traffic, but end-to-end performance depends on hardware kernel support, dequantization overhead, batch shape and whether the workload is memory- or compute-bound.

### 10/30 — Recitation 9
Measure output error and task quality against an FP16 baseline. Compare serialized weight size, peak memory and actual tokens/s, not just theoretical bit width.

**Study check:** compute affine quantization for a short vector, identify clipping and explain why 4-bit weights do not guarantee 4× speedup.

## Assigned reading
- NN Quantization
- AdaQuant
- LLM.int8()
- GPTQ

## Official milestone
HW5 due 10/26

