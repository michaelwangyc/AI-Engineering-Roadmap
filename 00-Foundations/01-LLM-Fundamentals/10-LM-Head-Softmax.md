# Lesson 10 — LM Head & Softmax

[English](10-LM-Head-Softmax.md) | [简体中文](10-LM-Head-Softmax.CN.md)

[Index](README.md) · [← 09](09-Modern-LLM-Architecture.md) · [11 →](11-Training-Alignment.md)

## Overview

A Transformer block returns hidden states, not words. This lesson converts those states into vocabulary scores, derives stable probabilities and training gradients, and explains how generation selects tokens. It bridges the architecture of Lessons 03–09 and the training/inference lessons that follow.

## Why learn this?

An AI engineer must understand why identical prompts can produce different answers, why a high logit is not factual confidence, why constrained decoding can improve syntax but not meaning, and how generation settings change cost and reliability.

## Learning objectives and lesson outline

1. Derive the LM head and weight tying with a complete numerical example.
2. Derive softmax, stable log-sum-exp and cross-entropy gradients.
3. Compare greedy, categorical sampling, temperature, top-k and top-p.
4. Explain beam search and constrained generation.
5. Implement sampling and test the distributions instead of relying on anecdotes.

## Part 1 — Hidden states to logits

Let hidden states H have shape [B,T,d], with B sequences, T positions and d features. The output weight W has one row per vocabulary item, shape [V,d]. Without a bias, the head computes

```math
Z=HW^\top,\qquad Z\in\mathbb{R}^{B\times T\times V}.
```

Each row of Z contains V scores (logits). They are real numbers, not necessarily positive and not normalized. For next-token inference, use the final valid position's hidden state; training commonly scores many positions in parallel. A tied head shares W with the input embedding table. In a padded batch the final valid position need not equal the last array index.

For a toy vocabulary [cat,dog,mat,floor], hidden row h=[1,2,3], and output weights

```math
W=\begin{bmatrix}0.1&0.2&0.1\\0.2&0.1&0.3\\0.3&0.5&0.4\\0.4&0.1&0.2\end{bmatrix},
```

the score for mat is 1(.3)+2(.5)+3(.4)=2.5. Full logits:

```math
z=hW^\top=[0.8,1.3,2.5,1.2].
```

The head compares the hidden representation with learned output rows. A logit is a relative score within this model and context, not an independent calibrated confidence.

## Part 2 — Softmax and numerical stability

For logits z and vocabulary size V, define

```math
p_i=\frac{\exp(z_i)}{\sum_{j=1}^V\exp(z_j)}.
```

Exponentiation makes weights positive; division normalizes them to sum to one. Adding the same scalar c to every score cancels:

```math
\frac{e^{z_i+c}}{\sum_j e^{z_j+c}}=\frac{e^{z_i}}{\sum_j e^{z_j}}.
```

In finite precision, $`e^{1000}`$ overflows in ordinary float64. Subtract $`m=\max(z)`$ before exponentiating:

```math
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},\qquad
\operatorname{LSE}(z)=m+\ln\sum_j e^{z_j-m}.
```

LSE is log-sum-exp. The log probability is $`\ln p_i=z_i-\operatorname{LSE}(z)`$, so it can be computed without first creating possibly underflowed probabilities.

For [1000,1000,999], shift to [0,0,-1]:

```math
p=\frac{[1,1,e^{-1}]}{2+e^{-1}}
\approx[0.422319,0.422319,0.155362].
```

A stable implementation still needs a defined policy for all-invalid rows or nonfinite inputs. In constrained decoding at least one legal continuation must be present, or the request must fail explicitly.

## Part 3 — Cross-entropy and its derivative

Let y be the correct next-token ID, and q a one-hot target distribution. Cross-entropy is

```math
\begin{aligned}
L&=-\sum_i q_i\ln p_i=-\ln p_y\\
&=\operatorname{LSE}(z)-z_y.
\end{aligned}
```

For target third token in the previous example, L=1+ln(2+exp(-1))≈1.861995. Differentiate LSE:

```math
\frac{\partial\operatorname{LSE}(z)}{\partial z_i}=\frac{e^{z_i}}{\sum_j e^{z_j}}=p_i.
```

Thus

```math
\frac{\partial L}{\partial z_i}=p_i-\mathbf{1}[i=y].
```

The derivative vector is approximately [0.422319,0.422319,-0.844638]. Gradient descent increases the target score and decreases competing scores locally. This is a gradient with respect to logits; actual weights receive gradients through the rest of the model. Passing softmax probabilities into PyTorch CrossEntropyLoss instead of raw logits is a bug: the loss interprets its input as logits and normalizes again.

## Part 4 — Generation policies and temperature

A language model defines a distribution; the decoder chooses a token. Greedy decoding selects $`\operatorname{arg\,max}_i z_i`$, so it is deterministic for fixed logits and a fixed tie rule. Categorical sampling draws from the probabilities. Even with an identical prompt, independent random draws may yield different continuations.

Temperature $`\tau>0`$ divides logits before normalization:

```math
p_i(\tau)=\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}.
```

For logits [2,1,0], $`\tau=1`$ gives approximately [.6652,.2447,.0900]. At $`\tau=0.5`$ the distribution is [.8668,.1173,.0159]; at $`\tau=2`$ it is [.5065,.3072,.1863]. Positive temperature preserves ordering but changes concentration. As temperature approaches zero, mass concentrates on maximal logits; literal division by zero is invalid. APIs may implement temperature zero as greedy or another deterministic policy. Temperature is not a truthfulness control.

Top-k sampling keeps the k largest scores, sets others to negative infinity, and renormalizes. For k=2 and probabilities [.50,.30,.15,.05], the new probabilities are [.625,.375,0,0]. Ties require a defined selection policy.

Top-p or nucleus sampling retains the shortest descending-probability prefix whose cumulative mass reaches p, including the threshold-crossing token. At p=.75 the same example retains .50 and .30, then renormalizes to .625 and .375. At p=.9 it retains the first three and renormalizes by .95. Unlike k, the nucleus size varies with distribution concentration. Apply temperature before top-p if that is the chosen implementation; different operation order changes results. Validate the exact serving API.

| Strategy | Uses randomness? | Main trade-off |
| --- | --- | --- |
| Greedy | No, given fixed scores/ties | Cheap but can choose poor sequence-level paths |
| Full sampling | Yes | Diversity and low-probability mistakes |
| Top-k | Yes | Fixed candidate count |
| Top-p | Yes | Adaptive candidate count |
| Beam search | Usually no | Multiple partial hypotheses, extra compute |

Beam search maintains several promising sequences ranked by cumulative log probability, sometimes adjusted for length. It is not a random draw from the next-token distribution. Suppose first choices A and B have probabilities .6 and .4. Their best next-token probabilities are .4 and .9; the two-step paths score .24 and .36 respectively. Greedy starts with A; width-two beam can retain B and select the higher-probability path. Beam search is not guaranteed to find the global optimum and can reduce diversity.

## Part 5 — Structured and constrained decoding

Suppose an API must return JSON. Prompting for JSON does not guarantee syntax. A grammar-constrained decoder tracks a parser state for the generated prefix. A token is legal if its entire decoded piece advances that state to a viable continuation. EOS is legal only when termination satisfies the grammar. Mask illegal candidates before selecting a token.

```math
p_i^{\mathrm{allowed}}=
\frac{\mathbf{1}[i\in S]e^{z_i}}{\sum_{j\in S}e^{z_j}}.
```

Here S is the allowed token set, assumed nonempty. The chapter's constrained_greedy example uses a finite set of strings to illustrate the principle, not a production JSON grammar. With allowed strings abc and abd, after prefix a, the whole pieces bc and bd are legal and z is not; EOS is premature. Byte-level tokenization can split characters or contain several syntax characters per token, so character-at-a-time checks are insufficient in general.

Syntactic validity is not semantic validity. A schema can require an integer age, while a business rule restricts its range and a database must verify identity. Validate output and tool arguments outside the model. Handle truncated outputs, stop reasons, empty legal sets and schema coverage. Never treat structured generation as authorization.

## Integrated implementation

Run this small demonstration in the chapter directory. It uses the shared stable softmax and a seeded generator. The samples are random observations, not the exact theoretical probabilities.

```python
import numpy as np
from fundamentals import softmax

rng = np.random.default_rng(42)
z = np.array([2., 1., 0.])
p = softmax(z)
assert np.allclose(p, softmax(z + 1000))
assert np.isclose(p.sum(), 1.)
order = np.argsort(-p)
k = np.searchsorted(np.cumsum(p[order]), .9) + 1
allowed = order[:k]
p_allowed = p[allowed] / p[allowed].sum()
samples = rng.choice(allowed, size=10000, p=p_allowed)
print(np.bincount(samples, minlength=len(z)) / len(samples))
```

Extend it with top-k, temperature, deterministic ties and an invalid-candidate check. Use fixed seeds for reproducibility; exact cross-hardware or cross-version determinism is not always guaranteed. Compare empirical frequencies against analytical probabilities with appropriate sampling tolerance.

## Engineering practice

For decode, only the last hidden row needs vocabulary projection to choose the next token. During teacher-forced training many rows are scored. Inspect cross_entropy and compare it with negative gathered log-softmax. For schema-constrained decode, mask invalid vocabulary entries before drawing a token; tokenization can put several syntax characters in one piece.

Trace `softmax` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_stability_and_preference_margin
```

## Summary

The LM head maps hidden states to vocabulary logits. Stable softmax yields probabilities, log-sum-exp supports cross-entropy, and its derivative is probability minus target. Generation policy determines how the next token is chosen. Temperature, top-k and top-p alter sampling; beam search retains partial hypotheses; grammar constraints restrict syntax but cannot establish truth or authorization.

## Knowledge checks

1. Derive the LM head weight shape for width 1024 and vocabulary 50,000.
2. Prove softmax invariance under constant shifts.
3. Compute loss and logit gradients for logits [0,0,0] and target 1.
4. Apply top-k=2 and top-p=.8 to [.6,.2,.15,.05]; explain the boundary convention.
5. Design a test distinguishing invalid JSON, truncated JSON and valid JSON with unauthorized actions.

## Interview questions

1. Why should a training loss take raw logits? How do top-p and temperature interact?

[Answer key](Interview-Answers.md#lesson-10)

## Primary references

- [Weight tying](https://arxiv.org/abs/1608.05859)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [Nucleus sampling](https://arxiv.org/abs/1904.09751)
