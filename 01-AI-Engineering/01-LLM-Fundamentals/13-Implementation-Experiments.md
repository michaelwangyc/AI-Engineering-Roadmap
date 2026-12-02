# Lesson 13 — Implementation & Experiments

[English](13-Implementation-Experiments.md) | [简体中文](13-Implementation-Experiments.CN.md)

[Index](README.md) · [← 12](12-Inference-KV-Cache.md) · [14 →](14-Technical-Interview.md)

## Mechanism

The shared model composes token lookup, causal GQA with RoPE, pre-norm residual blocks and a tied head. Test correctness independently of performance: hand-check a small case, compare NumPy with SDPA, then compare full and chunked logits using the same weights and IDs. The script fixes the seed and CPU threads, warms both paths via the parity check and alternates execution order. Prefix replay feeds predetermined IDs so both paths do the same work at each context length.

## Math and worked example

For a 32-token prefill and 64 replay steps, the cached path projects 32+64=96 token positions per layer; full recomputation projects 32+sum(33…96)=4160. Both compute attention against the growing prefix. In the lab, one batch, two layers, two KV heads, width 8 per head, 96 positions and float32 require 24,576 bytes of KV payload. Use absolute error plus a relative tolerance and inspect the first position of mismatch.

## Engineering practice

Run the tests and experiment below before modifying anything. Next vary one factor such as sequence length or KV heads, repeat with new seeds, and report latency distributions with the environment. The lab has no padding, allocator paging, real service queue or distributed execution. It uses concatenation for cache growth, which copies prior state. CPU medians measure the replay loop and do not estimate GPU serving tail latency or deployment throughput.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

### Run the lab

Run from this chapter directory with Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python experiments.py
```

### Observed results

All 14 tests passed, including the five existing bigram tests. Each path was timed eight times per KV-head count. The output reports medians.

```text
Darwin arm64, torch=2.15.0, numpy=2.5.5
'banana banana': bytes=13, tokens=1
'中文 banana': bytes=13, tokens=8
KV heads=1: bytes=12288, max_abs=7.63e-06, prefix_recompute_ms=29.71, cached_ms=15.99
KV heads=2: bytes=24576, max_abs=7.63e-06, prefix_recompute_ms=29.85, cached_ms=15.89
KV heads=4: bytes=49152, max_abs=7.63e-06, prefix_recompute_ms=29.68, cached_ms=15.79
Repeated-sequence training loss: 38.7890 -> 0.0001
```

One tokenizer example is in the training corpus, so the token counts illustrate corpus dependence. Training loss is on the same repeated sequence and measures optimization plumbing. Cache timings describe this CPU setup and model. The payload formula explains the change across KV-head counts.

## Interview questions

1. Your cache benchmark is slower than the reference on short prompts. What would you examine before redesigning it?

[Answer key](Interview-Answers.md#lesson-13)

## Primary references

- [PyTorch testing documentation](https://docs.pytorch.org/docs/stable/testing.html)
- [PyTorch benchmark utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
