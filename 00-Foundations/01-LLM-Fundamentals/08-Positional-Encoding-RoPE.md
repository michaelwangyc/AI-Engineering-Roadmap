# Lesson 08 — Positional Encoding & RoPE

[English](08-Positional-Encoding-RoPE.md) | [简体中文](08-Positional-Encoding-RoPE.CN.md)

[Index](README.md) · [← 07](07-Transformer-Block.md) · [09 →](09-Modern-LLM-Architecture.md)

## Overview

Self-attention compares content across positions. But language is ordered: "dog bites man" and "man bites dog" contain the same words and have different meanings. This lesson explains how Transformers represent order, then derives the rotation used by many modern decoder-only models.

## Why learn this?

Position information affects attention, context length, cached decoding, and compatibility between model checkpoints. RoPE is particularly important for debugging a model that behaves correctly on a full prompt but incorrectly when tokens are appended incrementally.

## Learning objectives and lesson outline

1. Understand permutation equivariance and what a causal mask does and does not encode.
2. Learn absolute, sinusoidal and relative position representations.
3. Derive two-dimensional rotation and rotary position embeddings.
4. Calculate a RoPE example and prove the relative-position identity.
5. Compare ALiBi and context-extension methods.
6. Verify RoPE in code and diagnose KV cache position errors.

## Part 1 — Why content alone is insufficient

Without positions or masks, self-attention is permutation equivariant: rearranging the input rows rearranges the output rows in the same way. Let P be a permutation matrix and X be the original hidden states. With shared position-wise projections,

```math
Q'=PQ,\quad K'=PK,\quad V'=PV.
```

Then

```math
Q'(K')^\top=P(QK^\top)P^\top.
```

Row softmax preserves the corresponding permutation of rows and columns, so

```math
\operatorname{Attn}(PX)=P\operatorname{Attn}(X).
```

This does not say the output sequence is unchanged; it says the layer has no inherent preference for an absolute order beyond its input arrangement. A fixed causal mask breaks arbitrary permutation equivariance by allowing only earlier positions. Causal attention can therefore learn some order information even without explicit position encodings. However, visibility alone is not an explicit numeric representation of relative distance, and learned position mechanisms give the model additional structure.

## Part 2 — Absolute position embeddings

A learned absolute position embedding table $`P_{\mathrm{emb}}`$ has shape $`[L_{\max},d]`$, where $`L_{\max}`$ is the configured maximum positions. At position p, add the corresponding row to the token vector:

```math
x_p=e_{\mathrm{token}(p)}+P_{\mathrm{emb}}[p,:].
```

This adds $`L_{\max}\times d`$ trainable parameters and makes the same token at different positions start with different representations. For example, token vector [1,2], position zero vector [.1,.2], and position one vector [.3,-.1] yield [1.1,2.2] and [1.3,1.9]. Positions beyond the learned table are undefined unless the model or table is extended.

The original Transformer used sinusoidal encodings instead of a learned table:

```math
\begin{aligned}
PE(p,2i)&=\sin(p/10000^{2i/d}),\\
PE(p,2i+1)&=\cos(p/10000^{2i/d}).
\end{aligned}
```

p is the position index, i indexes frequency pairs. With $`d=4`$, the two angular frequencies are 1 and .01 radians per token. Thus

```math
\begin{aligned}
PE(0)&=[0,1,0,1],\\
PE(1)&\approx[0.841471,0.540302,0.010000,0.999950].
\end{aligned}
```

Different frequencies provide different scales of position variation. The trigonometric addition identities allow a fixed relative offset to be represented by linear transformations of sinusoidal pairs. A formula can compute encodings beyond training length, but extrapolating to those positions does not guarantee model quality.

## Part 3 — Relative position and rotation

Relative schemes represent the distance between a query at position p and a key at position q, rather than relying exclusively on their absolute coordinates. RoPE (Rotary Position Embedding) applies a position-dependent rotation to each pair of projected query/key features.

For a column vector in two dimensions, a counterclockwise rotation by angle theta is

```math
R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}.
```

Rotating vector [a,b] produces [a cos(theta)−b sin(theta), a sin(theta)+b cos(theta)]. The matrix is orthogonal:

```math
R(\theta)^\top R(\theta)=I,\qquad R(\theta)^\top=R(-\theta).
```

Consequently it preserves vector norms. Rotations compose by adding angles:

```math
R(\alpha)R(\beta)=R(\alpha+\beta).
```

RoPE chooses different angular frequencies for different feature pairs. With even head width $`d_h`$ and base b (often 10000, but checkpoint-specific),

```math
\omega_j=b^{-2j/d_h},\qquad j=0,\ldots,d_h/2-1.
```

For position p, each pair is rotated by pω_j. The full transformation $`R_p`$ is a block-diagonal matrix of these pair rotations. Implementations typically compute sin/cos and pairwise products rather than constructing that full matrix.

## Part 4 — Why RoPE encodes relative position

Let $`q_p`$ and $`k_q`$ denote the unrotated content vectors at positions p and q. To avoid ambiguity, p and q here are position indices; $`q_p`$ is the query vector, not a scalar position. Their rotated score (column-vector notation) is

```math
\begin{aligned}
\tilde q_p^\top \tilde k_q
&=(R_pq_p)^\top(R_qk_q)\\
&=q_p^\top R_p^\top R_q k_q\\
&=q_p^\top R_{q-p} k_q.
\end{aligned}
```

In each pair, the product R($`p\omega_j`$)ᵀR(qω_j) is R((q−p)ω_j). This proves that the position-dependent part of the dot product depends on the relative offset when the underlying content vectors are held fixed. It does not imply that contextual queries and keys are invariant to moving an entire sequence: earlier layers, masking and available context can change their content.

RoPE changes Q and K before attention score computation. It typically leaves V unchanged because the positional mechanism is expressed through matching. The softmax, scaling and causal mask still apply.

## Part 5 — Numerical RoPE example

Use one feature pair and angular frequency $`\omega=\pi/2`$ purely for teaching. Choose unrotated query and key both equal to $`[1,0]^\top`$. At positions p=2 and q=3,

```math
\tilde q_2=R(\pi)\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}-1\\0\end{bmatrix},\qquad
\tilde k_3=R(3\pi/2)\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}0\\-1\end{bmatrix}.
```

Their dot product is zero. The relative position formula gives the same answer:

```math
[1,0]R(\pi/2)\begin{bmatrix}1\\0\end{bmatrix}=0.
```

At key position 4, rotation is $`2\pi`$, so the key is $`[1,0]^\top`$ and its dot product with the position-2 query is −1. Moving both positions by the same offset preserves this rotated score for fixed content. In causal attention, a future key would still be masked; this example isolates the positional score independently of the mask.

A real model uses many frequencies. For $`d_h=4`$, base=10000 and vector [1,0,1,0], position 1 rotates adjacent pairs by 1 and .01 radians:

```math
\operatorname{RoPE}(x,1)\approx[0.540302,0.841471,0.999950,0.010000].
```

The input norm and output norm are both $`\sqrt{2}`$, up to rounding. Do not confuse this rotation with the sinusoidal encoding added to the input in Part 2.

## Part 6 — ALiBi, long contexts and extrapolation

ALiBi (Attention with Linear Biases) is an alternative relative approach. A causal head h with positive slope $`m_h`$ can use a score bias that penalizes distant past positions:

```math
S_{ij}^{(h)}=\frac{q_i k_j^\top}{\sqrt{d_h}}-m_h(i-j),\qquad j\le i.
```

It adds a distance-dependent bias rather than rotating Q/K. Different heads can have different slopes.

RoPE can be evaluated at positions larger than the training length, but model quality may degrade because learned patterns face different position distributions and rotations. Position interpolation approximately maps extended positions into the original range. For original length L and target L', one illustrative scaling uses

```math
p'=p\frac{L}{L'}.
```

This changes relative angular increments and may require continued training or calibration. Other scaling methods adjust frequencies differently; do not assume they are interchangeable or universally supported. Increasing the configured maximum context length also does not remove quadratic prefill work or linear KV memory growth. Validate retrieval accuracy at several positions, long-range tasks, short-context regressions and serving resource limits.

## Part 7 — Implementation and cache correctness

The shared rope function in fundamentals.py operates on $`[B,H,T,d_h]`$ and rotates adjacent channels. It constructs positions and frequencies, broadcasts cos and sin to the appropriate axes, and interleaves the rotated results. Some production implementations split the head into two halves rather than pairing adjacent features. Both can represent the rotation with a suitable change of basis, but a checkpoint's learned projections must agree with its convention.

Example code for the lab's convention:

```python
import torch
from fundamentals import rope

x = torch.tensor([[[[1., 0., 1., 0.]]]])
y = rope(x, torch.tensor([1]))
expected = torch.tensor([[[[0.540302, 0.841471,
                           0.999950, 0.010000]]]])
assert torch.allclose(y, expected, atol=1e-6)
assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1))
```

KV cache stores keys after rotation. If prefill processed four tokens at positions 0,1,2,3, then the new token's query and key must use position 4. Starting positions at zero again can produce wrong logits even when tensor shapes are correct. Do not rotate existing cached keys a second time. Position offsets must also account for padding, packing, sliding windows or other serving-specific semantics; the chapter lab uses unpadded full histories.

Compare full-sequence logits with token-by-token or multi-token-chunk decoding at matching positions. Verify the earliest divergence, not just the final generated string. Then deliberately reset the position offset in a local copy and test whether the invariant fails. For relative-position tests use fixed input vectors and compare their scores after a common shift; use dtype-appropriate tolerances.

## Engineering practice

The lab pairs adjacent features. The pinned Llama implementation rotates halves; changing pairing conventions requires compatible projection weights. Cached keys have already been rotated, so rotate new keys and queries at their absolute offset. A longer configured window can still degrade quality; evaluate accuracy by position and length after applying any RoPE scaling.

Trace `rope` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_rope_relative_position
```

## Summary

Position mechanisms give attention explicit order or distance structure. Learned absolute embeddings use a position table; sinusoidal encodings add fixed multi-frequency vectors; RoPE rotates Q/K pairs to produce relative-position-sensitive dot products; ALiBi adds a distance bias. Causal masking still determines legal visibility. Extended context needs empirical validation, and cached decoding must preserve the trained positional convention and correct absolute offsets.

## Knowledge checks

1. Explain permutation equivariance without a mask and why a fixed causal mask changes the argument.
2. For sinusoidal width $`d=4`$, derive the two frequencies and the position-zero vector.
3. Prove $`R(a)^\top R(b)=R(b-a)`$, then apply it to two RoPE pairs.
4. Explain why norm preservation does not mean the attention scores are unchanged.
5. A model passes prefill tests but fails after the first cached decode step. List position-specific hypotheses and propose a full-vs-cached regression test.

## Interview questions

1. Why does RoPE encode relative position? Why can prefill pass while incremental decode fails?

[Answer key](Interview-Answers.md#lesson-08)

## Primary references

- [Transformer sinusoidal positions](https://arxiv.org/abs/1706.03762)
- [RoFormer](https://arxiv.org/abs/2104.09864)
- [Position interpolation](https://arxiv.org/abs/2306.15595)
- [ALiBi](https://arxiv.org/abs/2108.12409)
