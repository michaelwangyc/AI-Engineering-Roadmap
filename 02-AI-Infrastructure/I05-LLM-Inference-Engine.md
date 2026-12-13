# I05 · LLM Inference Engine

[English](I05-LLM-Inference-Engine.md) · [简体中文](I05-LLM-Inference-Engine.CN.md) · [Index](README.md) · [← I04](I04-PyTorch-Internals-and-AI-Compiler.md) · [I06 →](I06-Distributed-Computing-for-AI.md)

## Overview and learning objective

Build the CPU MiniVLLM engine from the existing F01 decoder. Follow one request from admission to final page release. Explain which invariants guarantee that changing scheduling does not change greedy output.

Prerequisite reading · [12-Inference-KV-Cache](../00-Foundations/01-LLM-Fundamentals/12-Inference-KV-Cache.md) · [13-Implementation-Experiments](../00-Foundations/01-LLM-Fundamentals/13-Implementation-Experiments.md)

## Mechanism and data flow

Load one model with a fixed architecture, vocabulary, dtype and weights for all comparison paths. The lab initializes a deterministic tiny checkpoint-equivalent state with a fixed seed. Prefill consumes known prompt tokens in chunks and writes per-layer KV. Decode feeds the last sampled token and appends one position. Logits at the last prompt position already predict the first generated token. Counting that first token twice causes a cache offset error.

## Derivation and worked example

```math
N_{pages}=\left\lceil(P+G-1)/S\right\rceil,\qquad M_{KV}=2LTH_{kv}d_hs
```

A prompt of five tokens with an eight-token generation budget materializes at most twelve KV positions. With four positions per page, reserve three pages. Map logical position seven to the second page and slot three. Our pool physically stores compact KV; equal-length groups gather pages into contiguous tensors for PyTorch attention. Production paged kernels read via block tables directly. Gather copies and conservative up-front reservation are deliberate costs of the CPU design.

## Implementation walkthrough

Read Engine.generate from left to right. Admission reserves the worst-case page count and rejects any request that cannot fit even in an empty pool. One scheduler tick groups equal cache offsets and chunk widths, so it never silently pads a causal mask. Completed sequences return their pages. The finally block releases pages after a forward error. FIFO admission can cause head-of-line blocking; a size-aware scheduler needs starvation controls.

[MiniVLLM](../06-Projects/MiniVLLM/engine.py)

From the Infra directory, after the setup described in the index, run

```bash
python ../06-Projects/MiniVLLM/engine.py
```

## Engineering trade-offs and diagnosis

Continuous admission replaces completed sequences between ticks. Chunked prefill bounds work per request per tick. Prefix caching across requests additionally requires matching model, token IDs, positions, adapters and isolation policy. FlashAttention reduces attention intermediate traffic; speculative decoding proposes tokens and needs a verifier plus correction to preserve the sampling distribution. Quantization changes payload and accuracy, CUDA Graph replay reduces launch overhead under compatible shapes, and structured decoding masks tokens using parser state. vLLM, SGLang and TensorRT-LLM integrate different kernels and schedulers; compare them with identical workloads and constraints. The project implements greedy CPU paging and batching, with F01 providing a separate finite-language decoding reference.

## Speculation, prefix reuse and constrained output

Suppose a draft proposes A,B with probabilities [.8,.2] and the target assigns [.5,.5]. Accept a draft token with probability min(1,p/q). Accepted mass is [.5,.2]; the rejected .3 must go to B, using the normalized positive residual of p−q. This restores the target marginal. A grammar mask changes the target distribution, so apply the same declared sampling semantics in the verifier. Separately, cached prefix K/V can be shared read-only. A partially occupied last page needs copy-on-write before appending divergent continuations. Request-local pages in MiniVLLM avoid that aliasing; their ownership tests are a starting point for a prefix-cache extension.

```math
a_i=\min(p_i,q_i),\qquad r_i=\frac{\max(p_i-q_i,0)}{\sum_j\max(p_j-q_j,0)}
```

## Independent exercise and English interview

Design a parity test that catches rotating cached keys twice and a test that catches stale pages after failure.

If the first emitted token is EOS, which resources can be reclaimed? Why is token parity insufficient to test a production scheduler?

[Separate answers](Interview-Answers.md#i05) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://arxiv.org/abs/2309.06180) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [Speculative decoding](https://arxiv.org/abs/2211.17192) · [SGLang](https://arxiv.org/abs/2312.07104) · [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
