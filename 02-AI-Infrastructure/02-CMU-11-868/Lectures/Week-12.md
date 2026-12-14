# Week 12 — LLM serving: vLLM, PagedAttention and SGLang

大模型推理引擎 · 11/09–11/13, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 11/9 — Serving and PagedAttention
Prefill processes prompt tokens and produces initial KV entries; decode generates subsequent tokens using cached K/V. KV memory for a batch of B sequences of length S is approximately 2 B S L H_kv D b bytes (L layers, H_kv KV heads, D head width, b bytes per element), ignoring allocation overhead. PagedAttention manages cache in blocks so sequences can grow without requiring a contiguous allocation. Continuous batching schedules active sequences across decode iterations.

### 11/11 — SGLang
Serving runtimes can exploit repeated prefixes by sharing cached computation. A radix-tree-like structure organizes token prefixes for reuse. Cache retention trades memory against future hits; request scheduling affects TTFT, inter-token latency and throughput.

### 11/13 — Recitation 11
Compare vLLM and SGLang using the same model, dtype, hardware, input distribution and generation limits. Measure TTFT, time per output token, tokens/s and tail latencies. Distinguish prefix-cache cold and warm conditions.

**Study check:** calculate KV cache bytes for GQA with 8 KV heads and explain internal fragmentation in block allocation.

## Assigned reading
- vLLM/PagedAttention
- ORCA
- SGLang

## Official milestone
HW6 due 11/13

