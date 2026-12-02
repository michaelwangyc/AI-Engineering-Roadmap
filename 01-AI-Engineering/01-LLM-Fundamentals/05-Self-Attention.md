# Lesson 05 — Self-Attention & QKV

[English](05-Self-Attention.md) | [简体中文](05-Self-Attention.CN.md)

[Index](README.md) · [← 04](04-Neural-Networks.md) · [06 →](06-Multi-Head-Attention.md)

## Mechanism

Self-attention projects one input into queries Q, keys K and values V. Queries specify what a row seeks, keys determine match scores and values carry the content to aggregate. Decoder causality allows position i to see positions j at or before i. Mask logits before softmax. For padding or custom masks, define how a row with no visible key is handled; the NumPy lab assumes every query has at least itself.

## Math and worked example

For Q,K:[T,d_h], scores are QKᵀ / √d_h with shape [T,T]. Independent zero-mean unit-variance components give dot-product variance d_h, so scaling keeps variance near one under those assumptions. For Q=K=I₂ and V=[[2,0],[0,4]], row 0 attends only to itself and outputs [2,0]. Row 1 has scores [0,1/√2], weights approximately [.330,.670], and output [.660,2.679].

## Engineering practice

Naive score and value multiplication cost O(T²d_h) and explicitly storing scores costs O(T²) per head. Read the SDPA mask contract: boolean True allows participation. Test future-token perturbations and compare with the NumPy implementation. For long sequences, fused tiled kernels can avoid materializing the score matrix while retaining dense attention.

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

## Interview questions

1. Why divide by the square root of head width? How would a test distinguish a reversed causal mask from a shape bug?

[Answer key](Interview-Answers.md#lesson-05)

## Primary references

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
