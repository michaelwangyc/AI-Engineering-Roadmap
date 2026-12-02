# Lesson 04 — Neural Networks & Forward Propagation

[English](04-Neural-Networks.md) | [简体中文](04-Neural-Networks.CN.md)

[Index](README.md) · [← 03](03-Embedding.md) · [05 →](05-Self-Attention.md)

## Mechanism

A linear layer applies the same affine map at each token. A feed-forward network (FFN) composes an expansion, an elementwise nonlinearity and a contraction. This mixes channels independently per token; attention mixes information across tokens. Training also retains intermediates needed by backpropagation, while inference can disable gradient tracking.

## Math and worked example

For X:[B,T,d], U:[d,m], b:[m], D:[m,d_out], compute A=XU+b, R=max(A,0), Y=RD. With X=[2,-1], U=I, b=[-1,0], D=[3,2] transposed, the hidden row is [1,0] and Y=3. For scalar upstream gradient 1, dL/dD=[1,0] transposed and dL/dA=[3,0] because the inactive channel has zero ReLU derivative. Two affine maps without the activation collapse to one.

## Engineering practice

PyTorch Linear stores weights as [out,in] and multiplies by their transpose. Trace the dimensions and perturb one active weight to check the gradient by finite differences. Wider FFNs increase activation memory and matrix multiplication cost. Compare both widths at fixed batch, sequence length and dtype.

Trace `mlp` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_embedding_and_mlp
```

## Interview questions

1. Why does an FFN need an activation? How would you catch a transposed weight bug when dimensions happen to be square?

[Answer key](Interview-Answers.md#lesson-04)

## Primary references

- [Backpropagation paper](https://doi.org/10.1038/323533a0)
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
