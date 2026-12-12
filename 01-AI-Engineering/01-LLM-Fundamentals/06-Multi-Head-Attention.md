# Lesson 06 — Multi-Head Attention

[English](06-Multi-Head-Attention.md) | [简体中文](06-Multi-Head-Attention.CN.md)

[Index](README.md) · [← 05](05-Self-Attention.md) · [07 →](07-Transformer-Block.md)

## Overview

Lesson 05 used one attention distribution per query. Multi-head attention runs several learned attention operations in parallel and combines their outputs. This lesson traces the complete tensor path and derives MHA, MQA and GQA parameter and cache costs.

## Why learn this?

Modern LLM inference capacity often depends on the number of KV heads, not merely the number of query heads or parameters. Understanding head layouts is necessary to inspect a model configuration, estimate memory, and diagnose wrong reshapes or cache bugs.

## Learning objectives and outline

1. Understand why multiple learned projection subspaces can be useful.
2. Trace projection, reshape, transpose, attention, concatenation and output projection.
3. Work a two-head numerical example.
4. Derive parameter counts and distinguish MHA, MQA and GQA.
5. Inspect the shared implementation and verify head ordering and cache size.

## Part 1 — Why multiple heads?

A single attention head computes one probability distribution over source positions for each query. Its output uses the same scalar weight for every channel of a given value vector. Multiple heads can use different projections and different distributions, allowing different information to be aggregated simultaneously. For example, one head might favor a nearby token while another favors a distant token. This is a possible behavior, not a guarantee that heads specialize into human-readable roles.

Let d be model width, H the number of query heads, and $`d_h=d/H`$ for a conventional equal-width design. Each head learns Q/K/V projections into its own subspace. MHA with fixed total width is not H full-width attention networks.

## Part 2 — Exact tensor path

Take batch B, sequence T, model width $`d=768`$, H=12, d_h=64. For ordinary MHA the fused or separate projections produce three tensors of shape $`[B,T,d]`$. Conceptually:

```math
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad W_Q,W_K,W_V\in\mathbb{R}^{d\times d}.
```

Split the last dimension into heads, then transpose time and heads:

```math
[B,T,768]\longrightarrow[B,T,12,64]\longrightarrow[B,12,T,64].
```

For each head h,

```math
O_h=\operatorname{softmax}\left(\frac{Q_hK_h^\top}{\sqrt{d_h}}+M\right)V_h.
```

The transpose above refers to the last two axes of K. Each head produces [B,T,64], and the attention scores have shape [B,12,T,T]. Merge head outputs along the channel dimension, then apply output matrix W_O:

```math
Y=\operatorname{Concat}(O_1,\ldots,O_H)W_O,\qquad W_O\in\mathbb{R}^{d\times d}.
```

The actual operation on $`[B,H,T,d_h]`$ is transpose back to $`[B,T,H,d_h]`$, then reshape to $`[B,T,d]`$. Simply reshaping the head-major tensor without transposing can silently mix positions. The output projection combines features across heads and restores the residual-stream width.

## Part 3 — Worked two-head example

Let T=2, d=2, H=2, $`d_h=1`$ and

```math
X=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad W_Q=W_K=I_2,\quad W_V=\begin{bmatrix}2&0\\0&4\end{bmatrix},\quad W_O=I_2.
```

Head 1 receives the first column and head 2 the second:

```math
Q_1=K_1=\begin{bmatrix}1\\0\end{bmatrix},\ V_1=\begin{bmatrix}2\\0\end{bmatrix},\qquad Q_2=K_2=\begin{bmatrix}0\\1\end{bmatrix},\ V_2=\begin{bmatrix}0\\4\end{bmatrix}.
```

Since $`d_h=1`$, scaling is one. With causal masking:

```math
S_1+M=\begin{bmatrix}1&-\infty\\0&0\end{bmatrix},\quad S_2+M=\begin{bmatrix}0&-\infty\\0&1\end{bmatrix}.
```

```math
A_1=\begin{bmatrix}1&0\\0.5&0.5\end{bmatrix},\quad A_2=\begin{bmatrix}1&0\\\frac{1}{1+e}&\frac e{1+e}\end{bmatrix}.
```

```math
O_1=\begin{bmatrix}2\\1\end{bmatrix},\quad O_2\approx\begin{bmatrix}0\\2.924234\end{bmatrix},\quad Y\approx\begin{bmatrix}2&0\\1&2.924234\end{bmatrix}.
```

The second query uses different distributions in its two heads. Notice that this is not the single-head answer of Lesson 05; splitting changes both the scores and their normalization. The toy head width is one to make arithmetic simple; the lab uses even head widths for RoPE.

## Part 4 — MHA, MQA and GQA

Use $`H_q`$ query heads and $`H_{kv}`$ KV heads, with $`d_h=d/H_q`$ and $`H_q`$ divisible by H_kv. In multi-head attention (MHA), H_kv=H_q. Multi-query attention (MQA) uses H_kv=1. Grouped-query attention (GQA) shares one key/value head among a group of query heads. For query head index h starting from zero:

```math
g=\frac{H_q}{H_{kv}},\qquad \operatorname{kv}(h)=\left\lfloor\frac{h}{g}\right\rfloor.
```

If $`H_q=4`$ and $`H_{kv}=2`$, heads 0 and 1 use KV head 0; heads 2 and 3 use KV head 1. Each query head still has its own query and attention distribution. Sharing does not reduce the number of score rows by the same factor as the cache.

Ignoring biases, Q and output projections each have $`d^2`$ parameters. K and V each have $`d\times H_{kv}\times d_h`$:

```math
N_{\mathrm{attn}}=2d^2+2dH_{kv}d_h.
```

For $`d=32`$, $`H_q=4`$, $`d_h=8`$:

| Architecture | KV heads | Q + K + V + O weights | KV scalars/token/layer |
| --- | ---: | ---: | ---: |
| MHA | 4 | 4096 | 64 |
| GQA | 2 | 3072 | 32 |
| MQA | 1 | 2560 | 16 |

For L layers, T tokens, B sequences and s bytes per scalar, the cache payload is

```math
M_{\mathrm{KV}}=2BLTH_{kv}d_hs.
```

Example: B=1, L=32, T=4096, $`H_q=32`$, $`d_h=128`$, FP16 (s=2). MHA requires 2 GiB and GQA with eight KV heads requires 512 MiB. MQA with one head requires 64 MiB. This excludes runtime workspace, allocator overhead and weights. Query attention still reads the history. Quality and speed must be measured: fewer KV heads reduce parameter and cache payload, but actual kernel reuse and model training affect throughput and quality.

## Part 5 — Implementation and experimental design

Inspect Attention.forward in fundamentals.py. Query projection emits width d; key and value projections emit H_kv×d_h. reshape and transpose put heads before time. The implementation rotates Q/K, appends compact KV cache, then repeat_interleave expands K/V for SDPA. This is a teaching implementation; real optimized kernels may consume shared KV directly without expansion. Verify the ordering with the following small check:

```python
import torch

x = torch.arange(12).reshape(1, 3, 4)
heads = x.reshape(1, 3, 2, 2).transpose(1, 2)
assert heads[0, 0, 1].tolist() == [4, 5]
assert heads[0, 1, 1].tolist() == [6, 7]
restored = heads.transpose(1, 2).reshape_as(x)
assert torch.equal(x, restored)
```

Next use the existing cached-chunks test to check full-prefix and incremental logits. In experiments.py compare cache bytes for KV heads 1, 2 and 4 at fixed query-head count. Because independently initialized networks differ, compare theoretical payload and correctness within each model, not their task accuracy as if only KV heads changed. Benchmark warmups, repeat measurements, and report hardware and dtype.

## Engineering practice

Trace reshape, head transpose, KV grouping and output flatten in LlamaAttention. The lab stores compact KV but repeats it for SDPA, which can allocate intermediates. Real throughput depends on the kernel and whether it reuses shared KV efficiently. Check split/merge with distinct sentinel values per head.

Trace `Attention` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## Summary

MHA uses separate attention distributions in learned subspaces, concatenates their outputs and applies an output projection. GQA and MQA share key/value heads while retaining query heads. KV cache payload scales with KV head count. Shape correctness and performance require separate validation.

## Knowledge checks

1. With $`d=1024`$, $`H_q=16`$ and $`H_{kv}=4`$, derive all projection/head shapes and the attention parameter count.
2. Which KV head does query head 13 use in this configuration?
3. Why does GQA not automatically divide dense attention arithmetic by four?
4. Write a sentinel-value test that detects an omitted transpose when combining heads.

## Interview questions

1. How does GQA reduce inference memory? Does it reduce the number of attention weight rows?

[Answer key](Interview-Answers.md#lesson-06)

## Primary references

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [Grouped-query attention](https://arxiv.org/abs/2305.13245)
- [Llama attention source](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py)
