# LLM Fundamentals

[Repository home](../../README.md) · [30-day roadmap](../../ROADMAP.md) · [Curriculum standard](../../CURRICULUM_STANDARD.md)

This chapter builds from token probabilities to the implementation and debugging of a causal language model. Start with basic algebra and Python. Each new chapter starts with its own diagnostic.

## Chapter workflow

1. **Diagnose at entry.** Explain the chapter concepts from memory and try one small calculation or implementation prompt. Keep individual answers and assessments in private learning notes.
2. **Adapt the route.** Start at the beginning when the core mechanisms are unfamiliar. If you can already explain a topic, attempt its exercise independently. Use the result to decide which lessons need a full pass.
3. **Study and build.** Read the theory, compute examples by hand, then implement and test. Record the setup and observed results for experiments you actually run.
4. **Assess before advancing.** Explain the mechanisms aloud in English, reproduce the key calculations and demonstrate your implementation. Revisit gaps and retest with a fresh example before starting the next chapter.

Try these entry prompts when starting this chapter. What does a causal language model output for a prefix? How would you score two successive tokens with probabilities 0.5 and 0.2? How does training on a known sequence differ from generating a continuation? If any answer is unfamiliar, begin with Lesson 01.

## Lesson sequence

| Lesson | Topic |
| --- | --- |
| 01 | [Language Modeling & LLM Fundamentals](01-Language-Modeling.md) · [简体中文](01-Language-Modeling.CN.md) |
| 02 | Tokenization |
| 03 | Embedding |
| 04 | Neural Networks & Forward Propagation |
| 05 | Self-Attention & QKV |
| 06 | Multi-Head Attention |
| 07 | Transformer Block |
| 08 | Positional Encoding & RoPE |
| 09 | Modern LLM Architecture |
| 10 | LM Head & Softmax |
| 11 | LLM Training & Alignment |
| 12 | LLM Inference & KV Cache |
| 13 | Implementation & Experiments |
| 14 | LLM Technical Interview |

Only Lesson 01 is published. Its [exit check](01-Language-Modeling.md#exit-check) ([中文版自测](01-Language-Modeling.CN.md#结课自测)) covers the probability model and the first lab. At chapter exit, also derive masked attention with shapes, implement and test it, and explain a reproducible decoding or caching experiment and its limitations.
