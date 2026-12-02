# Lesson 06 — Multi-Head Attention

[English](06-Multi-Head-Attention.md) | [简体中文](06-Multi-Head-Attention.CN.md)

[Index](README.md) · [← 05](05-Self-Attention.md) · [07 →](07-Transformer-Block.md)

## Mechanism

Multi-head attention (MHA) learns distinct projected subspaces and forms a separate softmax for each head. Concatenate head outputs and apply an output projection to mix them. Grouped-query attention (GQA) shares K/V across a fixed group of query heads. With one KV head this is multi-query attention (MQA); with one KV head per query head it is MHA.

## Math and worked example

For d=32, H_q=4 and d_h=8, Q has shape [B,4,T,8]. With H_kv=2, K and V are [B,2,T,8] and query heads 0–1 use KV head 0. The output concatenates four width-8 vectors per token. Ignoring bias, attention projection count is 2d²+2dH_kv d_h = 3072 vs 4096 for MHA. Cached K/V scalars per token per layer drop from 64 to 32.

## Engineering practice

Trace reshape, head transpose, KV grouping and output flatten in LlamaAttention. The lab stores compact KV but repeats it for SDPA, which can allocate intermediates. Real throughput depends on the kernel and whether it reuses shared KV efficiently. Check split/merge with distinct sentinel values per head.

Trace `Attention` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## Interview questions

1. How does GQA reduce inference memory? Does it reduce the number of attention weight rows?

[Answer key](Interview-Answers.md#lesson-06)

## Primary references

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [Grouped-query attention](https://arxiv.org/abs/2305.13245)
- [Llama attention source](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py)
