# Lesson 12 — LLM Inference & KV Cache

[English](12-Inference-KV-Cache.md) | [简体中文](12-Inference-KV-Cache.CN.md)

[Index](README.md) · [← 11](11-Training-Alignment.md) · [13 →](13-Implementation-Experiments.md)

## Overview

Training learns weights; inference uses them to generate outputs. This lesson follows a request from prompt serialization through prefill and token-by-token decode, then derives why the KV cache reduces repeated computation and what costs remain. It also introduces serving optimizations and measurements relevant to Agent and RAG applications.

## Why learn this?

An agent can be slow because of long prompts, model generation, queueing, tool calls or retries. Understanding inference helps distinguish these sources. It also helps budget context, select a model and reason about throughput, latency and memory rather than assuming a larger server fixes every problem.

## Learning objectives and outline

1. Trace prefill, first-token sampling and subsequent decode.
2. Derive cached attention and the complexity difference.
3. Calculate cache shapes and memory with a growing sequence.
4. Compare batching, paging, prefix reuse, FlashAttention and speculative decoding.
5. Measure TTFT, ITL, TPOT, throughput and cost fairly.
6. Implement full-vs-cached parity and diagnose common failures.

## Part 1 — Request execution from prompt to text

A service serializes messages, tool definitions and retrieved documents using a model-specific template. The tokenizer maps this sequence to IDs. The model receives the prompt and returns final-position logits, then a sampler selects a new token. When EOS or another stop condition is reached, generation ends. Otherwise the new token becomes input for another forward step.

For a three-token prompt [a,b,c], prefill processes positions 0,1,2 and produces the logits used to select d. At this instant, d is sampled but its own K/V need not yet be in the cache. The next forward step consumes d at position 3, appends its K/V, and produces logits for e. The following step consumes e and predicts f. This distinction avoids off-by-one cache accounting.

| Stage | Input consumed | Cached positions after forward | Next token selected |
| --- | --- | --- | --- |
| Prefill | a,b,c | 0,1,2 | d |
| Decode 1 | d | 0,1,2,3 | e |
| Decode 2 | e | 0,1,2,3,4 | f |

Prefill parallelizes across the known prompt positions under the causal mask. Decode is sequential across newly generated tokens, although each step uses parallel matrix operations and can be batched with other requests. A service may stream generated token pieces, but network chunks need not correspond one-to-one with model tokens.

## Part 2 — Why KV cache is mathematically valid

At layer l, each hidden row produces query, key and value projections. Because a causal decoder cannot use future tokens, appending a new token does not alter earlier hidden rows in an ideal deterministic forward pass with consistent positions and attention semantics. Their K/V projections can be reused at every layer.

Let $`K_{\mathrm{old}}`$ and $`V_{\mathrm{old}}`$ store the previous n positions. Compute $`q_{\mathrm{new}}`$, $`k_{\mathrm{new}}`$, $`v_{\mathrm{new}}`$ only for the new row; concatenate the new projections:

```math
K_{\mathrm{all}}=[K_{\mathrm{old}};k_{\mathrm{new}}],
\qquad V_{\mathrm{all}}=[V_{\mathrm{old}};v_{\mathrm{new}}].
```

The new query attends to all allowed keys:

```math
o_{\mathrm{new}}=\operatorname{softmax}\left(
\frac{q_{\mathrm{new}}K_{\mathrm{all}}^\top}{\sqrt{d_h}}\right)V_{\mathrm{all}}.
```

For a single new token with full causal history, every cached key and its own key is allowed. For a chunk of new tokens, apply an offset-aware causal mask; local query row zero is not necessarily absolute position zero.

A simple single-head example uses two previous scalar keys [1,2], values [10,20], and a new query 1, key 3, value 30. Head width is one. The scores are [1,2,3], and

```math
p=\frac{[e^1,e^2,e^3]}{e^1+e^2+e^3}
\approx[0.090031,0.244728,0.665241].
```

```math
o\approx0.090031(10)+0.244728(20)+0.665241(30)=25.752104.
```

Recomputing the old keys and values yields the same result, provided old representations are unchanged. The cache does not store the previous attention weights, and queries generally need not be cached for standard future decode. New queries use different scores against the same old keys. RoPE keys must already be rotated at their original positions.

## Part 3 — Complexity: what caching saves and what it does not

For dense attention with sequence length n and head width $`d_h`$, full-prefix recomputation performs $`\mathcal O(n^2d_h)`$ score/aggregation work per head and recomputes old projections and FFNs. With one new query against n keys, the attention portion is $`\mathcal O(nd_h)`$, plus the new token's projections and FFN. Thus a cache eliminates redundant historical computation, not the need to read history.

For a prompt of P tokens and N subsequent consumed decode tokens, compare attention arithmetic schematically:

```math
C_{\mathrm{recompute}}\propto P^2+\sum_{i=1}^N(P+i)^2,
\qquad
C_{\mathrm{cached}}\propto P^2+\sum_{i=1}^N(P+i).
```

This ignores constant factors, projection cost and hardware scheduling; it is not a latency prediction. For P=3,N=2, full lengths 3,4,5 give 9+16+25=50 dense score entries per head, whereas cached prefill and decode give 9+4+5=18. A triangular implementation may skip masked entries; the example compares rectangular dense score sizes.

Long prompt prefill often has substantial matrix-multiplication work; low-batch decode can be memory-bandwidth limited because weights and cached states must be read for relatively little computation per token. These are common regimes, not universal laws. Profile your actual accelerator, batch size, sequence lengths and kernel.

## Part 4 — KV cache memory

For B equally long sequences, L decoder layers, T cached tokens per sequence, $`H_{kv}`$ KV heads, head dimension $`d_h`$ and s bytes per element, K and V each hold $`B\times H_{kv}\times T\times d_h`$ elements per layer.

```math
M_{\mathrm{KV}}=2BLTH_{kv}d_hs.
```

For a 32-layer model, 8 KV heads, head width 128, FP16 and one sequence:

```math
M_{\mathrm{token}}=2(32)(8)(128)(2)=131{,}072\ \text{bytes}=128\ \text{KiB}.
```

At 4096 tokens:

```math
M_{\mathrm{KV}}=4096(128\ \text{KiB})=512\ \text{MiB}.
```

For 16 equally long live sequences the payload becomes 8 GiB. At 8192 tokens it doubles. Variable-length sequences replace BT with the sum of cached lengths; shared prefixes and page allocation can change actual allocated memory. Add weights, temporary activations, fragmentation, runtime workspace and generation headroom before setting concurrency.

A model with 32 query heads and 8 KV heads has one-quarter the cache payload of equivalent MHA with 32 KV heads, assuming identical layers and head width. Lower KV precision changes s; it can affect accuracy and kernel support. Never use query-head count blindly for GQA memory estimates.

## Part 5 — Serving optimization mechanisms

Static batching groups requests and processes them together, often waiting for the group to finish. Dynamic request batching accumulates work over a short window. Continuous or iteration-level batching allows completed sequences to leave and new ready sequences to enter between generation steps. It can improve utilization but requires scheduling and memory management, and long prefills can interfere with decode latency.

PagedAttention organizes KV state into logical blocks backed by physical blocks instead of requiring one contiguous maximal allocation. It reduces allocation waste and enables some sharing; it does not eliminate KV contents or change exact attention math. A final partially filled page still wastes some slots. Prefix caching reuses compatible already-computed prefix state across requests, unlike per-request caching. Matching text alone is insufficient: token IDs, model/adapter state, positions and attention semantics must agree. Tenant authorization and cache isolation must be enforced.

FlashAttention tiles attention and uses online normalization to avoid materializing full score matrices in high-bandwidth memory. PagedAttention addresses KV allocation and access. They solve different problems and may be used together.

Speculative decoding uses a draft model to propose several tokens, then the target model verifies the proposals in a batch. In an exact sampling variant, for a token proposed from draft distribution q, acceptance probability is

```math
a(x)=\min(1,p(x)/q(x)).
```

For q(x)=.6, p(x)=.3, acceptance is .5. If rejected, sample from the normalized positive residual $`[p-q]_+`$; if all proposals are accepted, the target can provide an additional token. With the proper procedure this preserves the target distribution, unlike blindly accepting draft tokens. Speed depends on acceptance, draft cost and target verification efficiency. Greedy speculative variants use different rules.

Quantization reduces weight or KV precision; it may improve bandwidth or capacity but introduces quality and kernel constraints. Benchmark each change independently. In this course we learn the mechanisms and CPU reference, not production GPU kernel implementation.

## Part 6 — Measuring inference in applications

Let $`t_0`$ be request start, $`t_1`$ first visible generated token arrival, $`t_N`$ last arrival, and $`t_f`$ service completion. For $`N>1`$:

```math
\begin{aligned}
\mathrm{TTFT}&=t_1-t_0,\\
\mathrm{ITL}_i&=t_i-t_{i-1},\quad i=2,\ldots,N,\\
\mathrm{TPOT}&=(t_N-t_1)/(N-1),\\
\mathrm{E2E}&=t_f-t_0.
\end{aligned}
```

Here TPOT is mean time per token after the first; measurement conventions vary. With arrivals 120,145,180 ms and completion 185 ms, TTFT=120 ms, ITLs=25 and 35 ms, TPOT=30 ms, E2E=185 ms. A one-token response has no post-first-token TPOT. Output throughput is total generated tokens across requests divided by wall-clock measurement duration, not the reciprocal of an arbitrary request's TTFT.

Separate client end-to-end times from server queue and compute times. Report prompt/output lengths, concurrency, p50/p95, timeouts, completed requests and hardware. A high-throughput service may have poor individual latency. For an agent, record model calls, tool wait, retrieval, retries and cost per successful task. Do not label all tool execution time as LLM inference latency.

## Integrated implementation and debugging

The lab TinyLM accepts per-layer past K/V and returns updated cache. Verify identical logits between a full forward and a split forward under evaluation mode:

```python
import torch
from fundamentals import TinyLM, cache_bytes

torch.manual_seed(7)
m = TinyLM(vocab=16).eval()
ids = torch.tensor([[1, 2, 3, 4, 5]])
with torch.no_grad():
    full, _ = m(ids)
    first, cache = m(ids[:, :3])
    second, cache = m(ids[:, 3:], past=cache)
    joined = torch.cat([first, second], dim=1)
assert torch.allclose(full, joined, atol=1e-5, rtol=1e-5)
print(cache_bytes(cache))
```

This code is a proposed runnable exercise, not a reported measurement. Inspect the shape of each layer's compact K and V. Then break the position offset or mask in a scratch copy, find the first divergent logits and restore the invariant. For performance, use warmups, repeated runs, fixed IDs and model, and explicit device synchronization where needed. A CPU experiment using cache concatenation is not representative of a paged GPU serving engine.

## Engineering practice

Measure time to first token (TTFT, including queueing when measured at client), inter-token latency (ITL), end-to-end latency and throughput as output tokens over wall-clock time. Report p50/p95 by prompt/output length and load, and count timeouts. For structured decoding, advance a parser state with the entire token piece and allow EOS only in an accepting state. Lab choices ["abc","abd"] at prefix "a" accept "bc" and "bd" but reject EOS and "z". Grammar guarantees cover syntax; validate data and schema semantics separately.

Trace `cache_bytes and constrained_greedy` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```


## Summary

Prefill processes known prompt tokens; decode consumes generated tokens to predict the next. Causality permits caching per-layer K/V, reducing repeated prefix work while still attending to history. Cache payload scales with layers, tokens, KV heads and element size. Continuous batching, paging, prefix reuse, FlashAttention and speculative decoding optimize different parts of serving. Measure quality, latency and cost in the actual workload.

## Knowledge checks

1. For a four-token prompt and two selected output tokens, state which tokens have been consumed just after the second selection.
2. Calculate FP16 KV payload for 24 layers, 4 KV heads, head width 128 and 8192 cached tokens.
3. Explain why GQA may increase concurrency without reducing TTFT.
4. Compare FlashAttention and PagedAttention.
5. Diagnose normal TTFT but worsening decode p95 at long context.
6. Explain why grammar-valid output may still be incomplete or semantically invalid.

## Interview questions

1. Why can lower KV head count improve serving capacity without lowering TTFT? How would you debug invalid JSON despite constrained decoding?

[Answer key](Interview-Answers.md#lesson-12)

## Primary references

- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [PagedAttention](https://arxiv.org/abs/2309.06180)
- [Speculative decoding](https://arxiv.org/abs/2211.17192)
- [XGrammar](https://arxiv.org/abs/2411.15100)
