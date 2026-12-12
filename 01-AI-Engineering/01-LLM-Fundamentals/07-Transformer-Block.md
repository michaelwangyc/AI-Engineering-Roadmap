# Lesson 07 — Transformer Block

[English](07-Transformer-Block.md) | [简体中文](07-Transformer-Block.CN.md)

[Index](README.md) · [← 06](06-Multi-Head-Attention.md) · [08 →](08-Positional-Encoding-RoPE.md)

## Overview

The previous lessons built token embeddings, feed-forward networks and multi-head attention separately. This lesson assembles them into a complete decoder block. A block is the repeated computational unit inside a decoder-only language model; the entire model also includes token embeddings, positional information, a final normalization (in many modern designs) and an LM head.

## Why learn this?

Knowing the attention formula is not enough to understand an LLM. Most of a model's parameters may lie in its FFNs, while normalization and residual paths influence whether a deep network trains stably. A good AI engineer can trace every shape and identify the source of a failure rather than treating a Transformer as a black box.

## Learning objectives and lesson outline

1. Understand the residual stream and the two sublayers of a decoder block.
2. Derive LayerNorm and RMSNorm, including a numerical example.
3. Explain residual connections and their gradient path.
4. Compare pre-norm and post-norm.
5. Derive standard and gated FFN shapes and parameter counts.
6. Walk through a complete block and inspect the implementation.

## Part 1 — The residual stream and block architecture

The residual stream is the sequence of hidden vectors passed through successive blocks. It starts from the model's input representations. A common modern pre-norm decoder block has two branches, masked self-attention and a position-wise FFN. The first exchanges information across positions, and the second applies nonlinear feature transformations within each position.

With X shaped $`[B,T,d]`$, a pre-norm block computes

```math
\begin{aligned}
U&=\operatorname{Norm}_1(X),\\
A&=\operatorname{CausalMHA}(U),\\
Y&=X+A,\\
V&=\operatorname{Norm}_2(Y),\\
F&=\operatorname{FFN}(V),\\
Z&=Y+F.
\end{aligned}
```

Here B is batch size, T is sequence length, and d is model width. A, Y, F and Z must all have the same shape $`[B,T,d]`$ for elementwise residual addition. The internal QKV and FFN tensors can have different widths. Do not confuse the symbol V for normalized Y in this diagram with the value projection inside attention.

```mermaid
flowchart TD
  X["Input X: B,T,d"] --> N1["Norm 1"]
  N1 --> A["Causal multi-head attention"]
  X --> R1["Residual add"]
  A --> R1
  R1 --> N2["Norm 2"]
  N2 --> F["Position-wise FFN"]
  R1 --> R2["Residual add"]
  F --> R2
  R2 --> Z["Output Z: B,T,d"]
```

A decoder-only block has no encoder-decoder cross-attention in this standard design. The original Transformer decoder included cross-attention; the modern decoder-only pattern is a related but distinct architecture.

## Part 2 — Normalization

Intermediate activations can vary in magnitude across positions and layers. Normalization controls their scale before another transformation. It is not the same as normalizing attention probabilities, and it does not mix different token positions.

For a hidden row x of width d, LayerNorm computes the mean and population variance over the feature axis:

```math
\begin{aligned}
\mu&=\frac1d\sum_{i=1}^d x_i,\\
\sigma^2&=\frac1d\sum_{i=1}^d(x_i-\mu)^2,\\
\operatorname{LN}(x)_i&=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta_i.
\end{aligned}
```

Gamma and beta are learned feature-wise scale and shift; epsilon prevents division by zero. For x=[3,4], gamma=[1,1], beta=[0,0], ignoring epsilon for the example,

```math
\mu=3.5,\quad \sigma^2=0.25,\quad \operatorname{LN}(x)=[-1,1].
```

RMSNorm instead uses the uncentered root mean square:

```math
r(x)=\sqrt{\frac1d\sum_{i=1}^d x_i^2+\varepsilon},\qquad
\operatorname{RMSNorm}(x)_i=\gamma_i\frac{x_i}{r(x)}.
```

For the same example,

```math
r(x)=\sqrt{\frac{9+16}{2}}=\sqrt{12.5},\quad
\operatorname{RMSNorm}(x)\approx[0.848528,1.131371].
```

Unlike LayerNorm, RMSNorm does not subtract the mean. Both use each token's own features rather than batch statistics. With unit scales and negligible epsilon, RMSNorm produces a vector whose mean square is one, not necessarily mean zero. Epsilon and dtype matter for near-zero activations; implementations often accumulate statistics in higher precision. Neither normalization guarantees stable training by itself.

## Part 3 — Residual connections and gradients

A residual branch computes $`y=x+F(x)`$, where F is a learned transformation. If F produces zero, the input passes through unchanged. By the chain rule, using column Jacobian notation,

```math
\frac{\partial y}{\partial x}=I+J_F(x),\qquad
\nabla_xL=(I+J_F(x))^\top\nabla_yL.
```

The identity term provides a direct gradient contribution in addition to the branch gradient. This helps deep networks learn modifications rather than reconstructing their inputs from scratch, although it does not mathematically guarantee nonvanishing gradients (the branch can cancel the direct contribution).

Pre-norm places normalization inside each residual branch:

```math
y=x+F(\operatorname{Norm}(x)).
```

Post-norm normalizes after the residual addition:

```math
y=\operatorname{Norm}(x+F(x)).
```

For pre-norm, the residual derivative contains an explicit identity outside the normalization. For post-norm, the normalization Jacobian multiplies the residual derivative. This difference can affect optimization in deep stacks. The original Transformer used post-norm; many modern decoder-only LLMs use pre-norm plus a final norm. Do not change norm placement in a trained checkpoint and expect identical behavior.

## Part 4 — Feed-forward networks inside a block

With row-vector inputs, a standard FFN expands to intermediate width m and contracts back to d:

```math
\operatorname{FFN}(x)=\phi(xW_{\mathrm{up}}+b_{\mathrm{up}})W_{\mathrm{down}}+b_{\mathrm{down}},
```

where $`W_{\mathrm{up}}`$ has shape $`[d,m]`$ and $`W_{\mathrm{down}}`$ $`[m,d]`$. ReLU and GELU are examples of activation functions. In many modern LLMs, a gated variant called SwiGLU uses a third projection:

```math
\begin{aligned}
g&=xW_g,\qquad u=xW_u,\\
\operatorname{SiLU}(g)&=g\odot\sigma(g),\qquad \sigma(a)=\frac{1}{1+e^{-a}},\\
\operatorname{SwiGLU}(x)&=(\operatorname{SiLU}(g)\odot u)W_d.
\end{aligned}
```

Both gate and up projections have shape $`[d,m]`$; the down projection has shape $`[m,d]`$. The elementwise product lets the gate modulate the other branch in an input-dependent manner. With biases omitted, the standard FFN has $`2dm`$ weights and the gated FFN has 3dm. To compare at roughly the same parameter budget, a gated FFN can use approximately two-thirds of the standard FFN intermediate width, subject to hardware-friendly rounding.

Example $`d=4096`$ and $`m=11008`$: a gated FFN has 135,266,304 weights (about 258 MiB in FP16). A full-width standard MHA block at this d has 67,108,864 projection weights, excluding biases. Actual architectures vary, and GQA reduces K/V projection parameters. Increasing FFN width affects both quality and computational cost.

## Part 5 — Integrated numerical example: one entire block

Use a deliberately small model with one token, $`d=m=2`$, unit RMSNorm scales, negligible epsilon, identity projections for attention and FFN, and no bias. This is a mathematical example, not a trained model. With one key, softmax must be [1]; position zero also has an identity RoPE rotation.

Step 1: normalize the input row.

```math
X=[3,4],\qquad U=\operatorname{RMSNorm}(X)\approx[0.848528,1.131371].
```

Step 2: causal attention has $`Q=K=V=U`$ and one allowed key. Since its weight is one, $`A=U`$ with identity output projection. Add the residual.

```math
Y=X+U\approx[3.848528,5.131371].
```

Step 3: Y is a positive scalar multiple of X, so RMSNorm produces the same row in this zero-epsilon illustration.

```math
V=\operatorname{RMSNorm}(Y)\approx[0.848528,1.131371].
```

Step 4: use identity gate, up and down projections. The i-th FFN output is SiLU(V_i)V_i.

```math
F_i=\frac{V_i^2}{1+e^{-V_i}},\qquad F\approx[0.504186,0.967797].
```

Step 5: add the second residual.

```math
Z=Y+F\approx[4.352714,6.099168].
```

The width remains two throughout the residual stream, but values change after each branch. For many tokens, attention is no longer trivial; the same two residual equations still apply. For multiple layers, Z becomes the next block's X. The final hidden state later maps to vocabulary logits, not at every residual addition.

## Part 6 — Code walkthrough and debugging

Read Block.forward in fundamentals.py. attn_norm maps the input, attention returns its output and a KV cache, the first addition updates x, ffn_norm normalizes it again, and gate/up/down form the second branch. The code uses nn.RMSNorm and F.silu; inspect them separately from the attention computation. Use the pinned LlamaDecoderLayer source in the existing engineering notes to compare the order of operations and residuals.

A practical invariant is that zeroing both branch output projections should turn a pre-norm block into the identity function. Run this proposed test in the chapter environment:

```python
import torch
from fundamentals import Block

block = Block(width=8, query_heads=2, kv_heads=1).eval()
x = torch.randn(2, 3, 8)
with torch.no_grad():
    block.attention.output.weight.zero_()
    block.down.weight.zero_()
    y, cache = block(x)
assert y.shape == x.shape
assert torch.equal(y, x)
```

The test intentionally leaves norm and input projections intact. It checks residual placement, not general attention correctness. For numerical debugging, log per-layer activation RMS, maximum absolute values, gradient norms during training, and whether nonfinite values first appear in normalization, attention, or the FFN. Compare a small FP32 reference before changing epsilon, dtype or model architecture.

## Engineering practice

Compare Block.forward with the [pinned `LlamaDecoderLayer` implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py). Verify that zeroing both residual branches leaves the input unchanged. Changing normalization placement alters activation statistics and checkpoint compatibility. Residuals help gradient flow but do not guarantee numerical stability.

Trace `Block` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_logits_causality_and_tying
```

## Summary

A decoder block combines a residual stream, causal attention, normalization and a position-wise nonlinear FFN. Attention communicates across positions, FFN transforms each position, and residual additions preserve model width. LayerNorm centers and scales; RMSNorm scales without centering. Pre-norm and post-norm differ in both forward and gradient paths. SwiGLU gates one learned projection with another.

## Knowledge checks

1. Calculate LayerNorm and RMSNorm of [2,0] with unit scales, zero shift and negligible epsilon.
2. Derive a gated FFN's parameter count for $`d=768`$, $`m=2048`$, without bias.
3. Explain why residual branches must return model width even if their intermediate dimensions differ.
4. Explain why changing pre-norm to post-norm invalidates the original checkpoint function.
5. Verify the identity-branch test, then perturb a future token and check whether earlier hidden states change.

## Interview questions

1. What is the difference between pre-norm and post-norm? How would you isolate exploding activations?

[Answer key](Interview-Answers.md#lesson-07)

## Primary references

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [RMSNorm](https://arxiv.org/abs/1910.07467)
- [SwiGLU](https://arxiv.org/abs/2002.05202)
