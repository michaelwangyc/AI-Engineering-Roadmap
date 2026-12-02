# Lesson 10 — LM Head & Softmax

[English](10-LM-Head-Softmax.md) | [简体中文](10-LM-Head-Softmax.CN.md)

[Index](README.md) · [← 09](09-Modern-LLM-Architecture.md) · [11 →](11-Training-Alignment.md)

## Mechanism

The LM head converts hidden rows into vocabulary logits. The logits are unnormalized scores. Subtract the row maximum before exponentiation to stabilize softmax. Cross-entropy accepts logits and computes a stable log-softmax internally. Greedy decoding chooses argmax; temperature divides logits by a positive number, top-k restricts cardinality, and top-p retains the smallest sorted prefix reaching a probability threshold before renormalizing.

## Math and worked example

If H:[B,T,d] and W:[V,d], Z=HWᵀ:[B,T,V]. For logits [1000,1000,999], subtract 1000 to get [0,0,−1]; probabilities are approximately [.4223,.4223,.1554]. For the third token, loss is 1+log(2+e⁻¹)≈1.862. The log-sum-exp derivative is softmax, so the gradient of cross-entropy with respect to logits is p−one_hot(target). At top-p=.8, the first two tokens survive and renormalize to [.5,.5].

## Engineering practice

For decode, only the last hidden row needs vocabulary projection to choose the next token. During teacher-forced training many rows are scored. Inspect cross_entropy and compare it with negative gathered log-softmax. For schema-constrained decode, mask invalid vocabulary entries before drawing a token; tokenization can put several syntax characters in one piece.

Trace `softmax` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_stability_and_preference_margin
```

## Interview questions

1. Why should a training loss take raw logits? How do top-p and temperature interact?

[Answer key](Interview-Answers.md#lesson-10)

## Primary references

- [Weight tying](https://arxiv.org/abs/1608.05859)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [Nucleus sampling](https://arxiv.org/abs/1904.09751)
