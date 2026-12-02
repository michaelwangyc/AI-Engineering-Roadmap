# Lesson 12 — LLM Inference & KV Cache

[English](12-Inference-KV-Cache.md) | [简体中文](12-Inference-KV-Cache.CN.md)

[Index](README.md) · [← 11](11-Training-Alignment.md) · [13 →](13-Implementation-Experiments.md)

## Mechanism

Prefill processes the prompt and builds per-layer K/V; each decode step projects the new token and attends to cached keys and values. Decode with dense attention still scans history. Continuous batching schedules ready tokens across requests, and paged allocation reduces fragmentation and supports sharing in compatible contexts. Speculative decoding proposes tokens with a draft model and verifies them with the target; the acceptance and correction procedure determines whether it preserves the target distribution.

## Math and worked example

With B sequences of equal length T, L layers, H_kv heads, head width d_h and s bytes per scalar, cache payload is 2BLTH_kv d_h s. For B=1, L=32, T=4096, H_kv=8, d_h=128 and s=2, this is 512 MiB before allocation overhead. A decoding query at absolute index 5 can attend to keys 0 through 5 even if its local query row is 0. Dense full-prefix recomputation makes a length-n step quadratic in n for attention; cache reuse makes it linear.

## Engineering practice

Measure time to first token (TTFT, including queueing when measured at client), inter-token latency (ITL), end-to-end latency and throughput as output tokens over wall-clock time. Report p50/p95 by prompt/output length and load, and count timeouts. For structured decoding, advance a parser state with the entire token piece and allow EOS only in an accepting state. Lab choices ["abc","abd"] at prefix "a" accept "bc" and "bd" but reject EOS and "z". Grammar guarantees cover syntax; validate data and schema semantics separately.

Trace `cache_bytes and constrained_greedy` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## Read a streaming trace

If a request starts at 0 ms and tokens arrive at 120, 145 and 180 ms, TTFT is 120 ms, and token intervals are 25 and 35 ms. Mean time per output token after the first is (180−120)/(3−1)=30 ms. If the server finishes at 185 ms, end-to-end latency is 185 ms. Server throughput uses total tokens across requests divided by measurement-window duration. Summarize request-level and token-level percentiles explicitly because pooling token intervals gives long outputs more weight.

When measuring reuse, separate per-request KV caching from cross-request prefix reuse. Prefix reuse requires compatible token IDs, positions, model state and attention semantics. FlashAttention changes how dense attention is computed and reduces intermediate memory traffic. PagedAttention changes where cached KV blocks live and how they are addressed. Profile prefill and decode separately before attributing a performance change.

## Interview questions

1. Why can lower KV head count improve serving capacity without lowering TTFT? How would you debug invalid JSON despite constrained decoding?

[Answer key](Interview-Answers.md#lesson-12)

## Primary references

- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [PagedAttention](https://arxiv.org/abs/2309.06180)
- [Speculative decoding](https://arxiv.org/abs/2211.17192)
- [XGrammar](https://arxiv.org/abs/2411.15100)
