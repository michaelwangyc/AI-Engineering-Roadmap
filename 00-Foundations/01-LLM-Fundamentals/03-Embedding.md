# Lesson 03 — Embedding

[English](03-Embedding.md) | [简体中文](03-Embedding.CN.md)

[Index](README.md) · [← 02](02-Tokenization.md) · [04 →](04-Neural-Networks.md)

## Overview

Lesson 02 turned text into token IDs. Here we turn those IDs into trainable vectors, then explain where vector features come from. We will distinguish input token embeddings, contextual hidden states and embeddings used for retrieval.

## Why learn this?

Every Transformer begins with numerical representations. Without this chapter it is impossible to reason about tensor shapes, training, weight tying or semantic search. A token ID is merely an address; treating it as a scalar feature would introduce an arbitrary ordering.

## Learning objectives and outline

1. Compare integer IDs, one-hot vectors and dense representations.
2. Derive embedding lookup and its shapes, including batches.
3. Follow gradients into an embedding matrix and understand learned similarity.
4. Distinguish contextual states, sentence embeddings and tied output weights.
5. Implement and test lookup and quantify its memory cost.

## Detailed lesson

### 1. Why a vector?

Suppose a toy vocabulary is {cat:0, dog:1, car:2}. The integer difference between cat and car is two, but that says nothing about semantic distance. If we represent each token by a one-hot vector, cat=[1,0,0], dog=[0,1,0], car=[0,0,1], every pair is orthogonal. One-hot vectors identify symbols exactly, but they are sparse, and by themselves express no learned similarity. Dense distributed representations use several trainable real-valued features per symbol. These features need not correspond to individually interpretable concepts.

### 2. What is the embedding table?

Let $`V=3`$, $`d=2`$ and $`E=\begin{bmatrix}1&2\\-1&3\\0&4\end{bmatrix}`$. E has one row per vocabulary entry and one column per learned feature. For ids=[2,0,2], lookup returns $`X=\begin{bmatrix}0&4\\1&2\\0&4\end{bmatrix}`$. The vocabulary table has shape $`[V,d]`$, and the current input has shape $`[T,d]=[3,2]`$. For two sequences of three tokens each, ids has shape $`[B,T]=[2,3]`$ and X has shape [2,3,2]. Batch size and sequence length are input dimensions, not parameters. The same row is reused even when an ID repeats.

The equivalent one-hot matrix for [2,0,2] is $`\begin{bmatrix}0&0&1\\1&0&0\\0&0&1\end{bmatrix}`$. Multiplication by E selects exactly the same rows. An implementation performs gather instead of allocating a huge one-hot matrix. If $`V=50{,}000`$ and $`d=768`$, E contains 38,400,000 parameters. In FP16 that is 76.8 MB (decimal); training also needs gradients and possibly optimizer states.

### 3. How does an embedding learn?

A randomly initialized embedding table is not a dictionary of ready-made meanings. It participates in a differentiable model whose predictions determine a loss. Gradients reach the selected rows through the downstream network. To isolate the idea, suppose the loss for a selected two-dimensional vector e is $`L=\frac{1}{2}\|e-r\|_2^2`$, where target r=[1,0], initial e=[0.2,0.4]. The derivative with respect to e is $`e-r=[-0.8,0.4]`$. With learning rate .1, gradient descent yields $`e'=[0.28,0.36]`$. The toy target is illustrative, not how LLM labels are constructed: an LLM learns from next-token cross-entropy propagated through all layers.

If an ID appears twice and receives gradients [1,0] and [2,3], its row gradient is [3,3], not the mean unless a loss normalization already caused scaling. Rows not selected receive no gradient from the input lookup itself; with weight tying, output projection can send gradients to additional rows. Optimizer effects such as weight decay can also change otherwise unused parameters.

### 4. Why might learned vectors encode meaning?

Words that occur in related contexts can receive related predictive signals. Word2Vec makes this idea explicit: CBOW predicts a center word from neighboring words; skip-gram predicts neighboring words from a center word. Negative sampling trains a binary discrimination objective between observed word-context pairs and sampled negatives. For score $`s=v^\top u`$, an observed pair contributes $`-\ln\sigma(s)`$, a negative contributes $`-\ln\sigma(-s)`$. If the positive score is 2 and one negative score is −1, losses are about .127 and .313. Minimizing them encourages useful discrimination, not a guarantee of human-interpretable axes. GPT instead learns input embeddings jointly with the full next-token network; it does not require a separate Word2Vec preprocessing step.

### 5. Similarity and the limits of static embeddings

Cosine similarity is $`\frac{a^\top b}{\|a\|_2\|b\|_2}`$, defined for nonzero vectors. Take a=[1,0], b=[2,1], c=[−1,0]. Then $`\operatorname{cosim}(a,b)=2/\sqrt{5}\approx0.894`$ and $`\operatorname{cosim}(a,c)=-1`$. Dot product also depends on length: scaling b by 10 changes the dot product but not cosine. These are mathematical comparisons, not evidence that arbitrary raw token rows provide good search rankings.

The token "bank" can initially have the same embedding in two contexts (assuming the same ID), while its later hidden states differ. A decoder-only model at a position can use preceding tokens; it cannot use future words. Thus "river bank" and "investment bank" can receive different representations. A sentence embedding model produces a fixed-size representation of a text, often using pooling and a retrieval-oriented training objective. Averaging GPT input embeddings is not equivalent to using a trained retrieval model. Retrieval training will be studied later.

### 6. Output weight tying

The input table E has shape $`[V,d]`$. For a hidden row $`h\in\mathbb{R}^{1\times d}`$, logits can be calculated as $`hE^\top\in\mathbb{R}^{1\times V}`$ when tying weights. This saves $`Vd`$ independent parameters compared with a separate output weight matrix, but does not eliminate the matrix multiplication or vocabulary-sized output. It also couples the two gradient paths. Not all model architectures tie weights.

### 7. Hands-on verification

Start with NumPy table indexing and the equivalent one-hot product. Use torch.nn.Embedding with a repeated ID, sum the output, call backward, and inspect weight.grad: for ids=[2,0,2] the row gradients are [1,1], [0,0], [2,2]. Predict them first. Then trace TinyLM.tokens and TinyLM.head in fundamentals.py. Verify that their weights share storage, not merely equal values. Change a token ID and inspect which initial row changes. Avoid treating the tiny random model's vector neighbors as a semantic benchmark.


## Mechanism

A token ID is an address. A learned embedding maps that address to a feature vector; contextual hidden states arise later from attention and nonlinear transformations. An input table E has shape $`[V,d]`$ for vocabulary V and model width d. IDs [B,T] become $`[B,T,d]`$. Several occurrences of an ID start from the same lookup row before positional or contextual computation.

## Math and worked example

We use row vectors; batch and position sums use one-based indices, while token IDs (vocabulary row indices) start at zero. $`V`$ is vocabulary size, $`d`$ embedding width, $`T`$ sequence length, and $`B`$ batch size.

```math
\begin{aligned}
E&\in\mathbb{R}^{V\times d},\\
I&\in\{0,\ldots,V-1\}^{B\times T},\\
X_{b,t,:}&=E_{I_{b,t},:}.
\end{aligned}
```

Thus $`X\in\mathbb{R}^{B\times T\times d}`$. A single sequence example (batch axis omitted):

```math
E=\begin{bmatrix}1&2\\-1&3\\0&4\end{bmatrix},\qquad I=[2,0,2]
```

The one-hot matrix $`O`$ selects the rows, equivalently performing a lookup:

```math
X=OE=\underbrace{\begin{bmatrix}0&0&1\\1&0&0\\0&0&1\end{bmatrix}}_{3\times3}\underbrace{\begin{bmatrix}1&2\\-1&3\\0&4\end{bmatrix}}_{3\times2}=\underbrace{\begin{bmatrix}0&4\\1&2\\0&4\end{bmatrix}}_{3\times2}
```

During lookup backpropagation, gradients from all uses of the same row are added:

```math
\frac{\partial L}{\partial E_{j,:}}=\sum_{b=1}^{B}\sum_{t=1}^{T}\mathbf{1}[I_{b,t}=j]\frac{\partial L}{\partial X_{b,t,:}}
```



```math
\frac{\partial L}{\partial E_{2,:}}=[1,0]+[2,3]=[3,3]
```

Toy training example: target vector $`r=[1,0]`$, initial embedding $`e=[0.2,0.4]`$, learning rate $`\eta=0.1`$. Squared loss and update:

```math
\begin{aligned}L(e)&=\tfrac{1}{2}\|e-r\|_2^2=\tfrac{1}{2}(0.64+0.16)=0.4,\\\nabla_e L&=e-r=[-0.8,0.4],\\e'&=e-\eta\nabla_eL=[0.28,0.36].\end{aligned}
```

This is an illustrative loss; LLMs typically use next-token cross-entropy. In negative sampling, let $`s=v^\top u`$ be the word-context dot product and $`\sigma(s)`$ the sigmoid:

```math
\sigma(s)=\frac{1}{1+e^{-s}},\qquad L=-\ln\sigma(s_+)-\sum_{i=1}^{k}\ln\sigma(-s_i^-)
```



```math
s_+=2,\ s_1^-=-1\implies L\approx0.126928+0.313262=0.440190
```

Write cosim for the cosine similarity of nonzero vectors (not the cosine function applied to an angle):

```math
\operatorname{cosim}(a,b)=\frac{a^\top b}{\|a\|_2\|b\|_2}=\frac{\sum_{j=1}^{d}a_jb_j}{\sqrt{\sum_{j=1}^{d}a_j^2}\sqrt{\sum_{j=1}^{d}b_j^2}}
```



```math
a=[1,0],\ b=[2,1],\ c=[-1,0]\quad\Longrightarrow\quad\operatorname{cosim}(a,b)=\frac{2}{\sqrt{5}}\approx0.8944,\quad \operatorname{cosim}(a,c)=-1
```

LM head with tied output weights:

```math
\underbrace{z}_{1\times V}=\underbrace{h}_{1\times d}\underbrace{E^\top}_{d\times V}
```

Tying shares parameters, not probabilities, and does not eliminate the projection. Parameter count and memory:

```math
\begin{aligned}N_E&=Vd=50{,}000\times768=38{,}400{,}000,\\M_{\mathrm{FP16}}&=2N_E=76{,}800{,}000\ \text{bytes}=76.8\ \text{MB}.\end{aligned}
```



## Engineering practice

Inspect torch.nn.Embedding and TinyLM.head.weight in the lab. Tying saves $`Vd`$ weights and optimizer state for that parameter, while still computing the vocabulary projection. A 100,000 by 4096 table is about 781 MiB at two bytes per scalar. An average of these token rows has no guaranteed retrieval quality. Test semantic search with a model trained and evaluated for that objective.

Trace `embedding` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_embedding_and_mlp
```

## Summary

IDs are addresses; input embeddings are learned lookup results, while hidden states incorporate contextual computation. Training objectives and gradients determine representation quality. Retrieval embeddings are a separate use case.

## Interview questions

1. How does embedding lookup relate to a matrix multiply? What changes when the output and input tables are tied?

[Answer key](Interview-Answers.md#lesson-03)

## Primary references

- [Neural probabilistic LM](https://jmlr.org/papers/v3/bengio03a.html)
- [Weight tying](https://arxiv.org/abs/1608.05859)
- [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
