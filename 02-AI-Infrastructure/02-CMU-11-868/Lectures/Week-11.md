# Week 11 — Efficient fine-tuning and attention optimization

高效微调与注意力优化 · 11/02–11/06, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 11/2 — Fine-tuning
LoRA freezes W and learns a low-rank update ΔW = (α/r)BA, with A of shape r×d_in and B of shape d_out×r. Trainable parameters become r(d_in+d_out), instead of d_in d_out. QLoRA combines quantized frozen weights with trainable low-rank adapters. Reduced trainable state does not eliminate activation memory or all communication.

### 11/4 — Hardware-aware attention
Conventional attention can materialize an S×S score matrix per head. FlashAttention computes attention by tiles using online softmax; it maintains a running maximum and normalization sum, rescales previous partial results, and avoids storing the full score matrix in high-bandwidth memory. Exact attention still has quadratic arithmetic for dense sequences, while memory traffic improves. Later versions improve work partitioning, asynchronous execution and accelerator-specific utilization.

### 11/6 — Recitation 10
Compare adapter trainable parameter counts, and verify tiled attention against a stable reference across masks and sequence lengths.

**Study check:** calculate the LoRA parameter count for a 4096×4096 matrix at rank 16; derive the running softmax update after seeing a new tile.

## Assigned reading
- CIAT
- LoRA
- QLoRA
- FlashAttention 1–4

## Official milestone
Mid-term report due 11/4

