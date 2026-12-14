# Week 03 — LLM architecture and pre-training

大模型架构与预训练 · 09/07–09/11, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 9/9 — LLM architecture
A decoder block typically combines causal self-attention, residual connections, normalization and an MLP. For hidden width d, Q/K/V projections transform token states; attention uses softmax(QKᵀ/√d_h + mask)V. The mask forbids access to future positions. Position encodings supply positional information.

Pre-training usually predicts the next token using cross-entropy: L = −(1/N) Σ log pθ(x_t | x_<t), over scored positions. Teacher forcing permits parallel computation across training positions; generation remains sequential across dependent tokens. The system must handle activation memory, optimizer state, training data, and checkpoints.

### 9/11 — Recitation 3
Follow an annotated Transformer implementation and inspect tensor shapes, masking, residual paths and the loss shift. Verify that changing a future input cannot affect an earlier position's causal logits.

**Study check:** derive Q/K/V shapes for batch B, length S, heads H and head width D; verify causal masking in a small model.

## Assigned reading
- Attention Is All You Need
- DeepSeek-V2
- GPT-3
- Annotated Transformer

## Official milestone
HW2 due 9/9

