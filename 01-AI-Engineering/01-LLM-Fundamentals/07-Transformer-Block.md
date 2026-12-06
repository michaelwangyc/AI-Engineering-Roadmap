# Lesson 07 — Transformer Block

[English](07-Transformer-Block.md) | [简体中文](07-Transformer-Block.CN.md)

[Index](README.md) · [← 06](06-Multi-Head-Attention.md) · [08 →](08-Positional-Encoding-RoPE.md)

## Mechanism

A decoder block combines normalization, causal attention, residual additions and a position-wise FFN. Pre-norm applies normalization to the input of each branch; residuals preserve a direct additive path. LayerNorm centers and scales. RMSNorm scales by root mean square without subtracting the mean. A SwiGLU FFN gates an up-projected vector by the SiLU activation of a separate projection.

## Math and worked example

Write Y=X+Attn(RMS(X)), Z=Y+FFN(RMS(Y)). If F is one residual branch, the Jacobian of x+F(x) is I+J_F. With x=[3,4], unit scales and epsilon ignored, RMS is √12.5 and the normalized row is approximately [.849,1.131]. FFN equals D(SiLU(Gx) ⊙ Ux) in column-vector notation; gate and up both output m channels and down maps m to d.

## Engineering practice

Compare Block.forward with the [pinned `LlamaDecoderLayer` implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py). Verify that zeroing both residual branches leaves the input unchanged. Changing normalization placement alters activation statistics and checkpoint compatibility. Residuals help gradient flow but do not guarantee numerical stability.

Trace `Block` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_logits_causality_and_tying
```

## Interview questions

1. What is the difference between pre-norm and post-norm? How would you isolate exploding activations?

[Answer key](Interview-Answers.md#lesson-07)

## Primary references

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [RMSNorm](https://arxiv.org/abs/1910.07467)
- [SwiGLU](https://arxiv.org/abs/2002.05202)
