# Week 09 — Mixture-of-experts and distributed memory optimization

混合专家模型与分布式显存优化 · 10/19–10/23, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 10/19 — Mixture-of-experts systems
A router sends each token to a subset of experts. Sparse activation can increase total parameter capacity without activating all weights per token. Expert parallelism distributes experts across devices; token dispatch and combine use communication (often All-to-All). Uneven routing creates load imbalance, capacity pressure and stragglers. Compare expert utilization and communication overhead with dense alternatives.

### 10/21 — Distributed memory optimization
Training memory includes weights, gradients, optimizer states and activations. ZeRO shards optimizer state (stage 1), gradients as well (stage 2), then parameters too (stage 3); sharding decreases replicated storage but adds collectives and temporary buffers. Activation checkpointing recomputes parts of the forward pass to trade compute for memory.

### 10/23 — Recitation 8
Inspect token counts per expert and model-state memory estimates. Measure peak allocated and reserved memory separately when possible.

**Study check:** compare replicated Adam state with sharded state for R workers; explain why the theoretical per-worker saving is not the full peak-memory result.

## Assigned reading
- GShard
- Switch Transformer
- DeepSpeed-MoE
- DeepSeek-MoE
- ZeRO


