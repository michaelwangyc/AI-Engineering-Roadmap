# Lesson 03 — Embedding

[English](03-Embedding.md) | [简体中文](03-Embedding.CN.md)

[Index](README.md) · [← 02](02-Tokenization.md) · [04 →](04-Neural-Networks.md)

## Mechanism

A token ID is an address. A learned embedding maps that address to a feature vector; contextual hidden states arise later from attention and nonlinear transformations. An input table E has shape [V,d] for vocabulary V and model width d. IDs [B,T] become [B,T,d]. Several occurrences of an ID start from the same lookup row before positional or contextual computation.

## Math and worked example

For one-hot row e_i, e_i E = E[i]. With E=[[1,2],[-1,3],[0,4]], IDs [2,0] produce [[0,4],[1,2]]. Backprop through each gather scatters its gradient to the addressed row and adds gradients for repeated IDs. If ID 2 receives [1,0] and [2,3], its input-table gradient is [3,3]. With tied output weights it also receives gradient from the output projection.

## Engineering practice

Inspect torch.nn.Embedding and TinyLM.head.weight in the lab. Tying saves Vd weights and optimizer state for that parameter, while still computing the vocabulary projection. A 100,000 by 4096 table is about 781 MiB at two bytes per scalar. An average of these token rows has no guaranteed retrieval quality. Test semantic search with a model trained and evaluated for that objective.

Trace `embedding` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_embedding_and_mlp
```

## Interview questions

1. How does embedding lookup relate to a matrix multiply? What changes when the output and input tables are tied?

[Answer key](Interview-Answers.md#lesson-03)

## Primary references

- [Neural probabilistic LM](https://jmlr.org/papers/v3/bengio03a.html)
- [Weight tying](https://arxiv.org/abs/1608.05859)
- [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
