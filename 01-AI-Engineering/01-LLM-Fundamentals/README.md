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

Lessons 01–14 have received bilingual textbook-style revisions. Core display equations in Lessons 02–13 use GitHub math fences; languages share equations, code and reference experiments. Lesson 13 is the guided Mini GPT lab; Lesson 14 contains 45 English main questions, 45 follow-ups, four integrated cases and separate bilingual reference answers.

| Range | Content |
| --- | --- |
| 01–04 | Language modeling, tokenization, embeddings and neural networks |
| 05–08 | Attention, MHA/GQA, decoder block and RoPE derivations and examples |
| 09–12 | Modern architectures, output probabilities and sampling, training/alignment, inference/cache |
| 13 | [Mini GPT guided lab](13-Implementation-Experiments.md): implementation, training, generation and correctness/quality/performance experiments |
| 14 | [Closed-book English interview and defense](14-Technical-Interview.md) with [separate answers](Interview-Answers.md) |

Textbook revision is not evidence of learner mastery or proof that all new experiments have run. Lesson 13 distinguishes historical measurements from newly proposed exercises. Rendered-page inspection and ongoing corrections remain appropriate. Individual diagnostic records stay private.
