# LLM Fundamentals

[English](README.md) | [简体中文](README.CN.md)

[Repository home](../../README.md) · [30-day roadmap](../../ROADMAP.md) · [Curriculum standard](../../CURRICULUM_STANDARD.md)

This chapter builds from token probabilities to the implementation and debugging of a causal language model. Start with basic algebra and Python. Each new chapter starts with its own diagnostic.

## Chapter workflow

1. **Diagnose at entry.** Explain the chapter concepts from memory and try one small calculation or implementation prompt. Keep individual answers and assessments in private learning notes.
2. **Adapt the route.** Start at the beginning when the core mechanisms are unfamiliar. If you can already explain a topic, attempt its exercise independently. Use the result to decide which lessons need a full pass.
3. **Study and build.** Read the theory, compute examples by hand, then implement and test. Record the setup and observed results for experiments you actually run.
4. **Assess before advancing.** Explain the mechanisms aloud in English, reproduce the key calculations and demonstrate your implementation. Revisit gaps and retest with a fresh example before starting the next chapter.

Try these entry prompts when starting this chapter. What does a causal language model output for a prefix? How would you score two successive tokens with probabilities 0.5 and 0.2? How does training on a known sequence differ from generating a continuation? If any answer is unfamiliar, begin with Lesson 01.

## Lesson sequence

| Lesson | Topic | Translation |
| --- | --- | --- |
| 01 | [Language Modeling & LLM Fundamentals](01-Language-Modeling.md) | [简体中文](01-Language-Modeling.CN.md) |
| 02 | [Tokenization](02-Tokenization.md) | [简体中文](02-Tokenization.CN.md) |
| 03 | [Embedding](03-Embedding.md) | [简体中文](03-Embedding.CN.md) |
| 04 | [Neural Networks & Forward Propagation](04-Neural-Networks.md) | [简体中文](04-Neural-Networks.CN.md) |
| 05 | [Self-Attention & QKV](05-Self-Attention.md) | [简体中文](05-Self-Attention.CN.md) |
| 06 | [Multi-Head Attention](06-Multi-Head-Attention.md) | [简体中文](06-Multi-Head-Attention.CN.md) |
| 07 | [Transformer Block](07-Transformer-Block.md) | [简体中文](07-Transformer-Block.CN.md) |
| 08 | [Positional Encoding & RoPE](08-Positional-Encoding-RoPE.md) | [简体中文](08-Positional-Encoding-RoPE.CN.md) |
| 09 | [Modern LLM Architecture](09-Modern-LLM-Architecture.md) | [简体中文](09-Modern-LLM-Architecture.CN.md) |
| 10 | [LM Head & Softmax](10-LM-Head-Softmax.md) | [简体中文](10-LM-Head-Softmax.CN.md) |
| 11 | [LLM Training & Alignment](11-Training-Alignment.md) | [简体中文](11-Training-Alignment.CN.md) |
| 12 | [LLM Inference & KV Cache](12-Inference-KV-Cache.md) | [简体中文](12-Inference-KV-Cache.CN.md) |
| 13 | [Implementation & Experiments](13-Implementation-Experiments.md) | [简体中文](13-Implementation-Experiments.CN.md) |
| 14 | [LLM Technical Interview](14-Technical-Interview.md) | [简体中文](14-Technical-Interview.CN.md) |

## Chapter exit

Use the [shared lab and measured results](13-Implementation-Experiments.md), then complete the [timed interview](14-Technical-Interview.md) before opening the [answer key](Interview-Answers.md). Derive masked attention with tensor shapes, implement and test it, explain a reproducible cache experiment, and choose a model under a latency and cost budget. Keep assessment records private.

## Textbook revision status

Lessons 01 and 02 have been revised in both languages against the [V2.1 curriculum standard](../../CURRICULUM_STANDARD.md). The audit reviewed the English and Chinese versions of Lessons 03–14. Shared gaps include an overview, motivation, assessable objectives, a connected outline, a summary, and independent knowledge checks. The table records existing material and the gaps specific to each lesson. Lessons 13 and 14 retain their lab and mock-interview formats.

| Lesson | Existing material and remaining work |
| --- | --- |
| [03](03-Embedding.md) | Has a lookup and repeated-ID gradient example. Derive scatter-add from the one-hot expression and carry a batched input through lookup, tying, and verification. |
| [04](04-Neural-Networks.md) | Has a scalar ReLU example. Work through batched shapes, all parameter gradients and the finite-difference check in a single runnable case. |
| [05](05-Self-Attention.md) | Has a causal attention diagram and worked output. Derive the variance step and trace the projections, mask matrix, row softmax, weighted sum, and parity test on the same input. |
| [06](06-Multi-Head-Attention.md) | Has shapes and parameter counts. Trace real numbers through split, grouping, concatenation, and output projection. Derive parameter and cache savings from the matrices. |
| [07](07-Transformer-Block.md) | Has RMSNorm and residual Jacobian examples. Compute both residual branches for one tiny block, including SwiGLU, then verify intermediate values and explain pre- versus post-norm behavior. |
| [08](08-Positional-Encoding-RoPE.md) | Has a relative-rotation identity. Derive it using 2D rotations and trace a cached decode example with a wrong offset and its corrected score. |
| [09](09-Modern-LLM-Architecture.md) | Has a serving-budget case. Add a token-level MoE router and weighted aggregation example, then connect compute and memory to the serving decision. |
| [10](10-LM-Head-Softmax.md) | Has stable softmax and top-p examples. Show the loss gradient step by step and compare temperature, top-k and top-p on one logits row with expected output. |
| [11](11-Training-Alignment.md) | Has a DPO margin derivative and LoRA parameter count. Trace one prompt and preference pair through masking, sequence scores and loss. Teach when the SFT, RLHF, DPO, GRPO and LoRA workflows apply. |
| [12](12-Inference-KV-Cache.md) | Has cache payload and streaming timing examples. Trace prefill and two decode steps with offset and cache shapes, then connect the trace to parity tests and latency measurement. |
| [13](13-Implementation-Experiments.md) | Already includes a runnable lab and historical measurements. Add a guided experiment with hypothesis, controlled independent variable, parity criterion, and an interpretation exercise with an answer. |
| [14](14-Technical-Interview.md) | Already has a timed mock and scoring criteria. Add a full worked diagnostic and a fresh equivalent mock with explicit success criteria and remediation by skill. |
