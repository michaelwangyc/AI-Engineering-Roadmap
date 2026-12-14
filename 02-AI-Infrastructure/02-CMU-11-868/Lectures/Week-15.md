# Week 15 — Efficient RL systems and KV cache optimization

高效强化学习系统和 KV Cache 优化 · 11/30–12/06, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 11/30 — Efficient reinforcement learning systems
Post-training with reinforcement learning often combines rollout generation, scoring, advantage estimation and policy updates. These components use different model roles and resources; rollout decoding can be memory-bound while policy updates need training state. Scheduling, placement and transfer of weights and experience determine overall utilization. ReaLHF addresses execution and resource organization for these workloads.

### 12/2 — Better KV cache for LLM serving
Cache reuse can avoid repeated prefill, but moving KV across hosts or reconstructing it from storage adds overhead. Cache compression reduces bytes at possible quality or decode-cost trade-offs. CacheGen explores encoded cache transfers; CacheBlend studies reuse of cached fragments in longer contexts, where positions and cross-fragment attention can prevent straightforward concatenation.

### 12/4 and 12/6 — Final project
Present results and submit the final report using the official requirements. Compare a controlled baseline, document hardware, and include failure cases and limitations.

**Study check:** draw a rollout-to-update pipeline; compare cache transfer, recomputation and compressed transfer under a bandwidth constraint.

## Assigned reading
- ReaLHF
- CacheGen
- CacheBlend

## Official milestone
Final presentation 12/4; final report 12/6

