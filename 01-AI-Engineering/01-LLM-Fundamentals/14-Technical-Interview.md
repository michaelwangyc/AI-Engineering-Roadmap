# Lesson 14 — LLM Technical Interview

[English](14-Technical-Interview.md) | [简体中文](14-Technical-Interview.CN.md)

[Index](README.md) · [← 13](13-Implementation-Experiments.md)

## Overview

A closed-book English technical interview and project-defense workbook spanning Lessons 01–13. These are original practice questions, not claimed company interview questions.

## Why learn this?

Strong entry-level engineers can independently explain mechanisms, derive shapes, implement invariants and diagnose unfamiliar failures rather than memorize definitions.

## Learning objectives and outline

Practice concepts, mathematics, implementation and trade-offs by domain; finish integrated cases; score evidence and retest weak areas after a delay.

## How to use this workbook

Answer the main question aloud before opening the follow-up or separate answer key. State assumptions, derivation, engineering implications and validation. Timed mock: model path 10 min, causal attention implementation 15 min, cache diagnosis 10 min, model choice 10 min, project defense 15 min.

## Question bank

### 1. Language modeling

**Q01. Derive the probability of a three-token continuation with conditionals .5, .2, .1. Explain why logs are used.**

<details>
<summary>Follow-up</summary>

What does this probability say about factual accuracy?

</details>

**Q02. A bigram has counts A→B=3, A→C=1. Compute MLE and add-one probabilities over B,C,D.**

<details>
<summary>Follow-up</summary>

Why is increasing n not always beneficial?

</details>

**Q03. For target probabilities .25 and .5, calculate mean NLL and perplexity.**

<details>
<summary>Follow-up</summary>

Can perplexity compare different tokenizers directly?

</details>

### 2. Tokenization

**Q04. Compare word, character, byte and subword tokenization.**

<details>
<summary>Follow-up</summary>

How does vocabulary size affect model parameters?

</details>

**Q05. Train two byte-BPE merges on two copies of abab, then encode ababab. Base IDs 97 and 98; new IDs start at 256.**

<details>
<summary>Follow-up</summary>

How are overlaps and ties handled?

</details>

**Q06. The tokenizer is replaced with one of identical vocabulary size and model quality collapses. Diagnose.**

<details>
<summary>Follow-up</summary>

Why is round-trip encoding insufficient?

</details>

### 3. Embeddings

**Q07. V=50,000, d=768, B=4, T=10. Derive table, output shape and FP16 memory.**

<details>
<summary>Follow-up</summary>

What does weight tying save?

</details>

**Q08. Explain lookup as one-hot matrix multiplication and derive repeated-ID gradients.**

<details>
<summary>Follow-up</summary>

How does a mean loss reduction affect this?

</details>

**Q09. Why are raw token embeddings not necessarily suitable retrieval vectors?**

<details>
<summary>Follow-up</summary>

When do cosine and dot-product rankings agree?

</details>

### 4. Neural networks

**Q10. Prove two affine layers without activation collapse into one.**

<details>
<summary>Follow-up</summary>

Why can negative ReLU activations have zero gradient?

</details>

**Q11. x=2,w=3,b=1,target=5,L=.5(y-target)^2. Derive output, loss and gradients.**

<details>
<summary>Follow-up</summary>

How can finite differences verify the gradient?

</details>

**Q12. Why does a position-wise FFN not mix tokens?**

<details>
<summary>Follow-up</summary>

What changes in a gated FFN?

</details>

### 5. Self-attention

**Q13. X:[6,512], query/key width 64, value width 32. Derive Q,K,V, scores and output shapes.**

<details>
<summary>Follow-up</summary>

How do cross-attention shapes differ?

</details>

**Q14. Derive the square-root scaling under independent zero-mean unit-variance components.**

<details>
<summary>Follow-up</summary>

What happens if we scale by d_k instead?

</details>

**Q15. Q=[1,2], K=[1,2], V=[10,20], head width one. Compute causal output.**

<details>
<summary>Follow-up</summary>

Why use negative infinity rather than zero to mask?

</details>

**Q16. Design a causality and numerical-stability test.**

<details>
<summary>Follow-up</summary>

Why can shape-only tests miss a reversed mask?

</details>

### 6. Multi-head attention

**Q17. d=1024, 16 Q heads, 4 KV heads. Derive projection/head shapes and map Q head 13.**

<details>
<summary>Follow-up</summary>

Compute the parameter count.

</details>

**Q18. Calculate attention weights for the previous configuration, without bias.**

<details>
<summary>Follow-up</summary>

Why is compute not reduced by four automatically?

</details>

**Q19. How do you test a head-merge bug with correct final shape?**

<details>
<summary>Follow-up</summary>

Why is a one-token test insufficient?

</details>

### 7. Transformer blocks

**Q20. Compute LayerNorm and RMSNorm of [2,0] with unit scales, zero shift and negligible epsilon.**

<details>
<summary>Follow-up</summary>

Which axis is normalized?

</details>

**Q21. Derive residual Jacobian and compare pre-norm/post-norm.**

<details>
<summary>Follow-up</summary>

What happens when both branch outputs are zero?

</details>

**Q22. Compare standard and SwiGLU FFN parameter counts for d=768,m=2048.**

<details>
<summary>Follow-up</summary>

Why match parameter or compute budgets in a comparison?

</details>

### 8. Positions and RoPE

**Q23. Explain permutation equivariance of unmasked attention and the effect of a causal mask.**

<details>
<summary>Follow-up</summary>

Does a causal mask explicitly encode distance?

</details>

**Q24. Prove RoPE relative-position identity and qualify its content assumption.**

<details>
<summary>Follow-up</summary>

Why is V usually not rotated?

</details>

**Q25. Cached decode resets position IDs to zero. How would you detect and fix it?**

<details>
<summary>Follow-up</summary>

What changes with padding or a sliding window?

</details>

### 9. Modern architectures

**Q26. Compare encoder-only, decoder-only and encoder-decoder attention pathways.**

<details>
<summary>Follow-up</summary>

Source length 7 and target length 4: cross-attention score shape?

</details>

**Q27. MoE: 8 experts of 100M weights, 200M shared, top-2. Derive total and active parameters.**

<details>
<summary>Follow-up</summary>

Why can MoE have poor tail latency?

</details>

**Q28. A 4-bit model is slower than FP16. Diagnose.**

<details>
<summary>Follow-up</summary>

How would reasoning budget affect model selection?

</details>

### 10. Output and decoding

**Q29. Derive cross-entropy gradient with respect to logits.**

<details>
<summary>Follow-up</summary>

Why pass raw logits to CrossEntropyLoss?

</details>

**Q30. Compute stable softmax for [1000,1000,999] and third-target loss.**

<details>
<summary>Follow-up</summary>

What if all candidates are masked?

</details>

**Q31. Probabilities [.5,.3,.15,.05]: apply top-k=2 and top-p=.9.**

<details>
<summary>Follow-up</summary>

Why does positive temperature preserve rank but change nucleus size?

</details>

**Q32. Explain why syntactically valid JSON can still be an unauthorized tool call.**

<details>
<summary>Follow-up</summary>

What if a token contains several syntax characters?

</details>

### 11. Training and alignment

**Q33. Distinguish teacher forcing, attention mask and loss mask.**

<details>
<summary>Follow-up</summary>

How does an unshifted label cause leakage?

</details>

**Q34. Two batches have 5 scored tokens with loss sum 8 and 15 with sum 9. Compute combined NLL.**

<details>
<summary>Follow-up</summary>

What if no targets are scored?

</details>

**Q35. Compare SFT, DPO, reward-model RLHF/PPO and GRPO.**

<details>
<summary>Follow-up</summary>

What can reward hacking look like?

</details>

**Q36. DPO policy gap 1, reference gap 2, beta=.5. Compute loss and gradient direction.**

<details>
<summary>Follow-up</summary>

Why align completion masks consistently?

</details>

**Q37. A 4096×1024 weight, rank16 LoRA. Compute trainable weights and explain QLoRA.**

<details>
<summary>Follow-up</summary>

When would RAG be better for changing facts?

</details>

### 12. Inference and serving

**Q38. A four-token prompt generates two tokens. How many cached positions just after second selection?**

<details>
<summary>Follow-up</summary>

What changes with speculative verification?

</details>

**Q39. Compute FP16 KV payload: 24 layers, 4 KV heads, head width128, length8192, batch1.**

<details>
<summary>Follow-up</summary>

How do variable lengths change the formula?

</details>

**Q40. Why does cached dense decode still become more expensive with longer context?**

<details>
<summary>Follow-up</summary>

Why may short CPU benchmarks show no speedup?

</details>

**Q41. Differentiate continuous batching, prefix cache, PagedAttention, FlashAttention, speculative decoding.**

<details>
<summary>Follow-up</summary>

Which requires tenant isolation for reused state?

</details>

**Q42. Arrivals 100,125,155,190 ms, completion200, start0. Compute TTFT, ITLs, TPOT and E2E.**

<details>
<summary>Follow-up</summary>

How would you distinguish buffering from model latency?

</details>

### 13. Implementation and debugging

**Q43. Train loss near zero, validation loss high. Diagnose.**

<details>
<summary>Follow-up</summary>

How do you design a final untouched test set?

</details>

**Q44. Full and cached logits diverge only with two-token chunks. Diagnose.**

<details>
<summary>Follow-up</summary>

Why is equal generated text insufficient evidence?

</details>

**Q45. A single CPU median shows speedup. What evidence is required for a production claim?**

<details>
<summary>Follow-up</summary>

When should a rollout be rolled back?

</details>

## Integrated cases

1. 24 GiB free, 512 MiB KV per 4096-token sequence. Compute the arithmetic ceiling, doubled-length case and halved KV-head case; explain workspaces and generation headroom.
2. TTFT stable but long-context p95 ITL rises after rollout. Propose matched workload, diagnostic steps and rollback criteria.
3. Two configurations succeed on 80/90 of 100 tasks for total costs 100/180. Compute cost per success and select under at least 88 successes plus a latency budget.
4. JSON is truncated at the token budget. Distinguish syntax, semantics, authorization and safe recovery.

## Project defense and assessment

Present Mini GPT in five minutes: motivation, architecture, parameter/cache budget, one derivation, one real experiment, failure and limitations. Score each answer 0–2 on mechanism, derivation, implementation/validation, trade-offs, English. Internal target at least 9/10 with no zero and all core invariants passed. This is not a company cutoff. Revisit the corresponding lesson, retest with new examples after a delay, and conduct at least three independent English mock interviews.

## Summary

Readiness requires independent derivation, implementation, validation and debugging. Audit against actual target job descriptions; no hiring outcome is guaranteed.

[Separate answer key](Interview-Answers.md#expanded-workbook)

## Primary references

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [GQA paper](https://arxiv.org/abs/2305.13245)
- [vLLM PagedAttention paper](https://arxiv.org/abs/2309.06180)
