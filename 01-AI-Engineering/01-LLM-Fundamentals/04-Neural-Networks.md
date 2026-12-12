# Lesson 04 — Neural Networks & Forward Propagation

[English](04-Neural-Networks.md) | [简体中文](04-Neural-Networks.CN.md)

[Index](README.md) · [← 03](03-Embedding.md) · [05 →](05-Self-Attention.md)

## Overview

We now have vectors but no mechanism to transform them. This lesson develops affine layers, nonlinearities, forward computation, loss and gradient updates, then connects them to the position-wise FFN in a Transformer.

## Motivation and learning objectives

A chain of purely linear transformations cannot express a general nonlinear function. To understand Transformer blocks, trace both tensor shapes and training signals. By the end, calculate a neuron and a small MLP by hand, use the chain rule to derive gradients, distinguish inference from training, and explain why the FFN changes features without exchanging information across positions.

## Lesson outline

1. Neurons and affine layers; 2. Nonlinear activation; 3. MLP forward and shapes; 4. Loss and backpropagation; 5. Optimization and stability; 6. Transformer FFN practice.

## Detailed lesson

### 1. A neuron computes a weighted combination

For a row x=[x₁,x₂], weights w=[w₁,w₂] and bias b, a neuron first computes z=x₁w₁+x₂w₂+b. If x=[2,−1], w=[.5,−1], b=.1, z=1+1+.1=2.1. A layer with m neurons applies m different weight vectors to the same input. Using row vectors, X:[T,d], W:[d,m], b:[m], Z=XW+b:[T,m]. Broadcasting applies the bias to every row. The same parameters apply to all token positions. PyTorch stores nn.Linear.weight as [m,d], so its computation uses the transpose of that stored matrix.

### 2. Why nonlinearity is essential

Consider f(x)=xW₁+b₁ followed by g(y)=yW₂+b₂. Substituting gives g(f(x))=x(W₁W₂)+(b₁W₂+b₂). Stacking affine layers alone produces another affine transformation. Nonlinear activation breaks this equivalence. ReLU(z)=max(0,z), sigmoid(z)=1/(1+exp(−z)), SiLU(z)=z sigmoid(z), GELU(z)=zΦ(z), where Φ is the standard normal cumulative distribution. ReLU has a sharp boundary and zero gradient on the negative side; sigmoid saturates for large magnitudes; SiLU and GELU are smoother and widely used in modern networks. For z=−1, ReLU=0, sigmoid≈.269, SiLU≈−.269. These are not interchangeable: changing activations changes the learned function and checkpoint compatibility.

### 3. Complete forward pass

Let x=[2,−1], W₁=[[1,0],[0,1]], b₁=[−1,0], W₂=[[3],[2]]. Compute z=xW₁+b₁=[1,−1]; h=ReLU(z)=[1,0]; y=hW₂=3. Suppose the target t=1 and L=0.5(y−t)²=2. This scalar loss quantifies the model's error. In language modeling the target is typically a token ID and the loss is cross-entropy, rather than this regression loss, but the chain rule works the same way.

### 4. Backpropagation by hand

From L=0.5(y−t)², ∂L/∂y=y−t=2. Since y=3h₁+2h₂, ∂L/∂h=[6,4]. ReLU derivative is 1 for z>0 and 0 for z<0 (implementation chooses a convention at zero); therefore ∂L/∂z=[6,0]. For W₂, ∂L/∂W₂=hᵀ×2=[[2],[0]]. For W₁, the outer product xᵀ(∂L/∂z) gives [[12,0],[−6,0]]; ∂L/∂b₁=[6,0]. A batch sums or averages contributions according to the loss reduction. These are gradients of the original forward pass; update all parameters using those gradients, not by recomputing each gradient after changing another weight.

Using SGD with learning rate .01, W₂ becomes [[2.98],[2]], W₁ becomes [[.88,0],[.06,1]], b₁ becomes [−1.06,0]. The new first preactivation is .64, so the prediction is .64×2.98=1.9072 and loss ≈.4115. A sufficiently large step need not reduce loss. Verify the derivative of a weight numerically using central finite differences (L(w+ε)−L(w−ε))/(2ε) away from non-differentiable points.

### 5. Optimization and stable training

Gradient descent uses θ←θ−η∇L. Mini-batch SGD approximates the dataset gradient. Momentum smooths successive gradients; Adam maintains exponential averages of gradients and squared gradients and uses bias correction. AdamW decouples weight decay from the gradient-based update. A learning rate too high may cause divergence; one too low may yield little progress. Deep networks multiply Jacobians along paths, potentially producing vanishing or exploding gradients. Residual connections, normalization, initialization and gradient clipping help manage different aspects of stability. Gradient clipping is not a substitute for diagnosing invalid labels, masking or numerical errors.

Training generally records activations for backpropagation and stores gradients and optimizer state. During inference, fixed weights are used for forward computation without gradient tracking. Evaluation mode and no_grad solve different problems: evaluation mode switches behavior of layers such as dropout; no_grad disables autograd recording. Use both as appropriate.

### 6. Why a Transformer has an FFN

With input [B,T,d], a standard two-matrix FFN expands to [B,T,m], applies an activation independently to each channel, then projects to [B,T,d]. For d=768 and m=3072, the two matrices contain 2×768×3072=4,718,592 weights before biases. The FFN shares parameters across token positions but does not mix different positions directly. Attention mixes context across positions, while FFN provides nonlinear transformation of each contextual vector. Modern gated FFNs are covered in Lesson 07.

### 7. Integrated practice

Implement the forward example using NumPy, verify shapes and numerical gradients for W₁ and W₂, and compare with PyTorch autograd in float64. Use an asymmetric non-square matrix to catch accidental transposes. Perturb one token in a multi-token FFN input and verify the other output rows do not change. Then locate mlp and Block in fundamentals.py and compare the ReLU toy network with the gated SiLU implementation.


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

## Summary

Affine layers combine features; nonlinearities expand expressivity; the loss supplies a training signal and the chain rule propagates gradients. Transformer FFNs transform each position while attention communicates across positions.

## Interview questions

1. Why does an FFN need an activation? How would you catch a transposed weight bug when dimensions happen to be square?

[Answer key](Interview-Answers.md#lesson-04)

## Primary references

- [Backpropagation paper](https://doi.org/10.1038/323533a0)
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
