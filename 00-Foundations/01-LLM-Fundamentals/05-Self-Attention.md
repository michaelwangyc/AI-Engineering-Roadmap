# Lesson 05 — Self-Attention & QKV

[English](05-Self-Attention.md) | [简体中文](05-Self-Attention.CN.md)

[Index](README.md) · [← 04](04-Neural-Networks.md) · [06 →](06-Multi-Head-Attention.md)

## Overview

The previous lessons established how a token becomes a vector and how a neural network transforms a vector. A position-wise FFN alone cannot exchange information between token positions. Self-attention supplies that missing operation: it forms a new representation at each position by reading a weighted combination of other positions' representations.

## Why learn this?

Attention is the foundation of Transformers, contextual embeddings, causal generation, KV caching, and much of inference cost. An AI engineer must be able to distinguish learned projection parameters from input-dependent attention weights and diagnose masking, numerical stability and context-length problems.

## Learning objectives and lesson outline

1. Start with weighted aggregation and similarity.
2. Derive Q, K and V from the input hidden states.
3. Compute scaled dot-product attention, explaining scaling and masking.
4. Hand-calculate all matrices in a causal example.
5. Implement attention, verify causality, and analyze time and memory.
6. Understand why optimized kernels do not change the mathematical definition.

## Part 1 — Why contextual information is necessary

Consider "I deposited money at the bank" and "I walked along the river bank". Assuming bank has the same token ID in both inputs, its initial embedding is identical. A position-wise function would produce the same result from that identical vector. To disambiguate bank, the network needs a mechanism that reads nearby and distant context. In a decoder, only the current and preceding positions are available. A bidirectional encoder can also use future positions. Attention does not guarantee correct disambiguation, but gives the model a learnable mechanism for it.

A simple operation is weighted aggregation. If two values are v₁=[2,0] and v₂=[0,4], weights 0.25 and 0.75 produce:

```math
o=0.25v_1+0.75v_2=[0.5,3].
```

The output carries information from both source vectors. We need a way to determine those weights from the current input, rather than manually selecting them. A dot product measures alignment in a representation space; learned projections make that space task-dependent. Attention computes a separate set of weights for every query.

## Part 2 — Query, Key and Value

A query (Q) is the representation used to seek information. A key (K) is the representation used to score a source position. A value (V) is the information carried by that position. The database analogy is approximate: unlike exact database keys, keys in attention are learned vectors and matches are soft.

Use the row-vector convention throughout. Let sequence length be T, model width d, query/key width $`d_k`$, and value width d_v. For an input matrix X:

```math
\begin{aligned}
X&\in\mathbb{R}^{T\times d},\\
W_Q,W_K&\in\mathbb{R}^{d\times d_k},\quad W_V\in\mathbb{R}^{d\times d_v},\\
Q&=XW_Q,\quad K=XW_K,\quad V=XW_V.
\end{aligned}
```

The W matrices are learned parameters, shared across positions. Q, K and V are activations computed for this input at this layer. The dot product between query i and key j is

```math
q_i k_j^\top=\sum_{\ell=1}^{d_k}q_{i\ell}k_{j\ell}.
```

Separate Q and K projections allow asymmetric relevance: what position i seeks need not be the same as what it offers to others. A separate V projection allows the matching features and the transmitted information to differ. This is a design choice, not a mathematical requirement for all possible attention variants. Self-attention derives all three from the same input sequence; cross-attention derives queries from one sequence and keys/values from another.

## Part 3 — Scaled dot-product attention

Collect all scores in a matrix:

```math
S=\frac{QK^\top}{\sqrt{d_k}}\in\mathbb{R}^{T\times T}.
```

Row i is the query position, column j is the source key position. Why divide by the square root? Under the simplifying assumption that components of q and k are mutually independent, zero mean, and unit variance,

```math
\begin{aligned}
\mathbb{E}[q_\ell k_\ell]&=0,\\
\operatorname{Var}(q_\ell k_\ell)&=\mathbb{E}[q_\ell^2]\mathbb{E}[k_\ell^2]=1,\\
\operatorname{Var}(qk^\top)&=d_k,\\
\operatorname{Var}(qk^\top/\sqrt{d_k})&=1.
\end{aligned}
```

Large score magnitudes can saturate softmax, reducing useful gradients. Scaling controls typical magnitude under these assumptions; actual trained components need not be independent.

Normalize each query row, not the entire matrix.

The complete attention operation is:

```math
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}_{\mathrm{row}}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
```

 For an allowed key j,

```math
A_{ij}=\frac{\exp(S_{ij}+M_{ij})}{\sum_{r=1}^{T}\exp(S_{ir}+M_{ir})},\qquad O=AV.
```

The mask M is additive. A decoder's causal mask is

```math
M_{ij}=\begin{cases}0,&j\le i,\\-\infty,&j>i.\end{cases}
```

The exponential of negative infinity is zero, so future positions receive zero weight. Multiplying a forbidden score by zero is incorrect: exp(0)=1. A padding mask can additionally exclude padding keys. If every key in a row is masked, naive softmax is undefined; handle that case explicitly according to the implementation contract. Stable softmax subtracts the maximum allowed score before exponentiation.

## Part 4 — Complete worked example

Take two token vectors, model width and head width both two, and simple illustrative projection matrices:

```math
X=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad W_Q=W_K=I_2,\quad W_V=\begin{bmatrix}2&0\\0&4\end{bmatrix}.
```

Step 1: projection.

```math
Q=K=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad V=\begin{bmatrix}2&0\\0&4\end{bmatrix}.
```

Step 2: compute scores. For example the second query dotted with the first key is zero; with the second key it is one.

```math
QK^\top=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad S=\begin{bmatrix}1/\sqrt{2}&0\\0&1/\sqrt{2}\end{bmatrix}.
```

Step 3: mask the future. The first query cannot read the second key.

```math
S+M=\begin{bmatrix}1/\sqrt{2}&-\infty\\0&1/\sqrt{2}\end{bmatrix}.
```

Step 4: row-wise softmax. Since $`e^{1/\sqrt{2}}\approx2.0281`$,

```math
A=\begin{bmatrix}
1&0\\
\frac{1}{1+e^{1/\sqrt{2}}}&\frac{e^{1/\sqrt{2}}}{1+e^{1/\sqrt{2}}}
\end{bmatrix}
\approx\begin{bmatrix}1&0\\0.330238&0.669762\end{bmatrix}.
```

Step 5: aggregate values.

```math
O=AV\approx\begin{bmatrix}2&0\\0.660477&2.679046\end{bmatrix}.
```

The first output uses only its own value. The second reads both. Note that output shape is $`T\times d_v`$, not $`T\times T`$; the $`T\times T`$ matrix is weights. The real learned projection matrices are not identity matrices and the weights above are teaching numbers, not measurements from a trained model.

## Part 5 — Implementation and correctness

The shared NumPy reference causal_attention in fundamentals.py implements equal-length causal attention. Follow its code line by line: multiply Q by transposed K, scale, apply the lower triangular boolean mask, normalize on the last axis, multiply by V. Run this example from the lesson directory after installing the shared dependencies:

```python
import numpy as np
from fundamentals import causal_attention

x = np.eye(2)
q, k = x, x
v = x @ np.diag([2., 4.])
out, weights = causal_attention(q, k, v)
assert np.allclose(weights.sum(axis=-1), 1)
assert weights[0, 1] == 0
assert np.allclose(out[0], [2., 0.])
assert np.allclose(out[1], [0.660477, 2.679046], atol=1e-6)
```

Use the PyTorch SDPA comparison test in the engineering section below. Add a test with at least three positions, perturb a future token's K and V, and verify earlier rows remain identical. Test a non-square value width and large finite scores, and confirm all valid rows sum to one. Different libraries use different boolean mask conventions; check the API, not intuition.

## Part 6 — Complexity and practical limits

Computing $`QK^\top`$ needs $`\mathcal O(T^2d_k)`$ arithmetic and AV needs $`\mathcal O(T^2d_v)`$. The explicit score/weight matrix requires $`\mathcal O(T^2)`$ elements per head. When $`d_k=d_v=d_h`$, the attention computation is $`\mathcal O(T^2d_h)`$. QKV projections also cost $`\mathcal O(Td(2d_k+d_v))`$; do not confuse those costs with the attention matrix. Doubling T from 2048 to 4096 quadruples the number of dense scores, from 4,194,304 to 16,777,216 per head. FP16 score storage alone rises from 8 to 32 MiB.

FlashAttention uses tiling and online softmax to reduce materialized intermediates and memory traffic while computing dense attention (up to floating-point rounding). It does not generally turn dense attention into linear arithmetic. Sliding-window or sparse attention changes the allowed interactions and has different quality/cost trade-offs. During decoding, query length can be one while key length grows; KV caching avoids repeating old projections, not reading the entire history (Lesson 12).

Attention weights are not automatically faithful explanations of model decisions: values, output projections and later layers also matter. Inspect weights as one diagnostic signal rather than claiming that a large weight proves a specific reasoning step.

## Engineering practice

Naive score and value multiplication cost $`\mathcal O(T^2d_h)`$ and explicitly storing scores costs $`\mathcal O(T^2)`$ per head. Read the SDPA mask contract: boolean True allows participation. Test future-token perturbations and compare with the NumPy implementation. For long sequences, fused tiled kernels can avoid materializing the score matrix while retaining dense attention.

Trace `causal_attention` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_attention_matches_torch
```

## From projections to a context vector

```mermaid
flowchart LR
    X[Input hidden states] --> Q[Query projection]
    X --> K[Key projection]
    X --> V[Value projection]
    Q --> S[Scaled dot products]
    K --> S
    S --> A[Causal mask and row softmax]
    A --> O[Weighted sum]
    V --> O
```

Each output row is a convex combination of values before output projection. Adding a constant to all allowed scores of one row cancels in its softmax. Multiplying masked logits by zero would instead give masked keys a finite score, allowing them to receive nonzero weight.

## Summary

Attention creates input-dependent weights from learned query/key projections, then aggregates value vectors. Scale the scores, mask illegal keys before softmax, normalize each query independently, and multiply by V. Causality prevents future leakage. Dense attention has quadratic score complexity in sequence length; efficient kernels improve memory behavior without necessarily changing the math.

## Knowledge checks and exercises

1. For $`X\in\mathbb{R}^{5\times768}`$, $`W_Q\in\mathbb{R}^{768\times64}`$, $`W_K\in\mathbb{R}^{768\times64}`$, $`W_V\in\mathbb{R}^{768\times32}`$, derive Q, K, V, scores and output shapes.
2. Calculate the second row in Part 4 without a causal mask; explain why that row is unchanged but the first row changes.
3. Derive why scaling by $`d_k`$ rather than its square root would give variance $`\frac{1}{d_k}`$ under the toy assumptions.
4. Implement the future-token perturbation test; explain why passing only a shape test cannot establish causality.
5. Explain in English when a longer context can increase latency even if the model parameter count is unchanged.

## Interview questions

1. Why divide by the square root of head width? How would a test distinguish a reversed causal mask from a shape bug?

[Answer key](Interview-Answers.md#lesson-05)

## Primary references

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
