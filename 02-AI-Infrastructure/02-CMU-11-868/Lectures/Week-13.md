# Week 13 — LLM inference on TPU

TPU 上的大模型推理 · 11/16–11/20, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 11/16 and 11/18 — TPU inference I and II
Accelerator serving must accommodate prompt and decode shapes, cache placement and parallelism. JAX compilation may prefer static or bounded shapes; padding and bucketing reduce recompilation at the cost of extra work. KV cache layouts and sharding need to match attention kernels and device topology. Prefill and decode exhibit different arithmetic intensity and batch behavior.

### 11/20 — Recitation 12: industrial experience
Evaluate performance across workload distributions and hardware configurations. Separate compute time from communication, compilation and queueing. Industrial training and serving additionally require reproducible configuration and recovery plans.

**Study check:** compare padding overhead for two request lengths; explain why batch shape and sharding may affect TPU inference performance.

## Assigned reading
- Distributed training (industrial recitation)


