# Lesson 01 — Language Modeling & LLM Fundamentals

[简体中文](01-Language-Modeling.CN.md) · [Chapter index](README.md) · [Curriculum standard](../../CURRICULUM_STANDARD.md) · [Next — Tokenization](02-Tokenization.md)

## Overview

A causal language model answers a small question repeatedly: given the tokens so far, which token could come next, and with what probability? This lesson builds a model that can answer that question with a few counts, then shows how a neural model uses the same probability interface. We will train on three short sentences and trace one continuation through scoring, evaluation, and generation.

**Prerequisites.** You should be comfortable with fractions, sums, and Python lists and dictionaries. The lesson introduces conditional probability and uses natural logarithms. Recall that `exp(ln(x)) = x` for positive `x`, and that the log of a product is the sum of its logs. No neural-network library is needed for this lesson.

## Motivation

Suppose a support assistant completes a fluent sentence with the wrong product name. To diagnose it, you need to distinguish three questions. Did the model assign more probability to the wrong token? Did the decoder choose it despite a better alternative? Did the evaluation reward the right behavior in the first place? Those questions point to different components: model scores, decoding policy, and test data. Tokens also determine what the model can see and what a token budget counts.

## Learning objectives

- Convert a prediction task into prefixes, candidate tokens, and next-token targets.
- Factor a continuation probability and compute token-mean negative log-likelihood and perplexity.
- Convert logits to probabilities and explain which row of a causal model scores which token.
- Explain shifted training labels, causal masking, and how generation feeds its own outputs back into the model.
- Reproduce the bigram baseline by hand and in Python, then show a case where its context assumption fails.

## Lesson outline

1. [Tokens and conditional probability](#1-tokens-and-conditional-probability) defines the events the model predicts and joins successive predictions into a sequence score.
2. [Where the probabilities come from](#2-where-the-probabilities-come-from) estimates those conditionals from counts and then constructs them from neural logits.
3. [Training and evaluation](#3-training-and-evaluation) turns observed text into labels and turns sequence scores into comparable metrics.
4. [Generation](#4-generation) uses the same model outputs to choose new tokens instead of scoring a known target.
5. [Integrated lab](#5-integrated-lab) puts all four ideas together in the repository’s runnable baseline.

## 1. Tokens and conditional probability

A **tokenizer** maps text to a sequence of integer IDs using a finite **vocabulary**. A token might represent a whole word, a fragment, a byte, or a special marker. IDs index entries in a table. Their numeric spacing carries no meaning, and their mapping must match the model. Here we split on whitespace, so `i like tea` becomes three tokens. We write their names in place of IDs. `<BOS>` is a start marker used as context and `<EOS>` is a prediction target that can end a sequence. Production tokenizers may split spaces, punctuation, and Chinese text very differently.

A **prefix** is the available history for a prediction. A **conditional probability** such as $`P(\text{tea}\mid\text{i like})`$ is the chance assigned to `tea` given that prefix. Each possible next token has a nonnegative probability and the row sums to one. A new token changes the prefix, so the next row must be evaluated under the new condition. A **causal** language model uses past and present input positions to predict the next token. An **autoregressive** generator repeatedly uses its previously generated tokens as input.

To derive a sequence score, start with $`P(b\mid a)=P(a,b)/P(a)`$ for $`P(a)>0`$. Rearrange and apply the identity once more to a third event: $`P(a,b,c)=P(a)P(b\mid a)P(c\mid a,b)`$. Repeating yields the chain rule, with an implicit start marker:

```math
p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{\lt t}).
```

The chain rule does not assume independence. For the continuation `tea <EOS>` after `i like`, the first factor conditions on `i like`, and the second on `i like tea`. If they are $`3/8`$ and $`3/7`$, the probability is $`9/56`$. The prompt is supplied, so its own probability contributes no factor. Including EOS scores the event that the continuation ends after `tea`. Omitting it scores the event that the next token is `tea`, allowing the text to continue.

## 2. Where the probabilities come from

### A count model

A **bigram** counts transitions from one token to the next. Its modeling assumption is that only the last token matters. Train on `i like tea` twice and `i like coffee` once, adding start and end boundaries to each sentence. After `like`, two of three observations are `tea`. The raw estimate $`2/3`$ comes from dividing the transition count by the total count of outgoing transitions. Any unobserved transition gets zero, which makes every sequence containing that transition impossible under the baseline.

**Add-alpha smoothing** gives each of the $`V`$ possible outcomes a positive pseudocount $`\alpha`$. Summing the adjusted counts adds $`\alpha V`$ to the denominator, so the resulting probabilities still sum to one:

```math
p(v\mid u)=\frac{C(u,v)+\alpha}{\sum_w C(u,w)+\alpha V}.
```

Our predicted vocabulary is `<EOS>, coffee, i, like, tea`, so $`V=5`$. With $`\alpha=1`$, the row after `like` has adjusted counts $`[1,2,1,1,3]`$, which sum to 8. After `tea` the two observed transitions both end the sentence, giving EOS $`(2+1)/(2+5)=3/7`$. A row with no observations is uniform. This handles unseen transitions among known tokens. An unknown word still has no vocabulary entry. Increasing alpha pulls distributions toward uniform and assigns more mass to sparse events, including some implausible ones.

### A neural model

A neural language model computes scores from learned parameters. For one sequence of $`T`$ IDs, an **embedding** table supplies $`d`$ features per input position. A causal Transformer uses earlier positions to build contextual features, yielding $`H\in\mathbb{R}^{T\times d}`$. Its output projection (the **LM head**) multiplies each feature row by a weight matrix $`W\in\mathbb{R}^{d\times V}`$, giving $`Z=HW\in\mathbb{R}^{T\times V}`$ without bias. Row $`t`$ contains one score, or **logit**, for each candidate after input position $`t`$. Later lessons open up the Transformer itself. Here, treat it as a function transforming prefix IDs into that row.

Logits can be negative and can sum to any value. Exponentiation gives positive weights, and dividing by their sum normalizes the row. Subtracting its largest finite logit $`m`$ multiplies every weight by the same factor $`e^{-m}`$, which cancels:

```math
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},\qquad m=\max_j z_j.
```

For three candidates with logits $`[1000+\ln 2,1000,1000]`$, evaluating the original exponentials directly can overflow. Shift by $`1000+\ln 2`$ to get $`[0,-\ln 2,-\ln 2]`$ and weights $`[1,1/2,1/2]`$. Their sum is 2, giving probabilities $`[1/2,1/4,1/4]`$. For scoring in code, use a stable log-softmax or a cross-entropy routine that takes logits. Taking the log after rounding a tiny softmax probability to zero can lose a finite log score.

A longer prefix and shared learned representations let a neural model distinguish contexts such as `i like` and `you like` and transfer patterns across related inputs. Its context window is finite, training and inference cost more, and tracing a prediction to particular observations is harder than inspecting a count table. A likely next token can fit the surrounding language while expressing a factual error.

## 3. Training and evaluation

### Constructing the training rows

A causal model learns from text by using the next observed token as the label. The labels supply supervision without manual annotation, so this is **self-supervised learning**. Split `<BOS> i like tea <EOS>` into input `<BOS> i like tea` and target `i like tea <EOS>`.

| Input position | Visible input prefix | Target |
| --- | --- | --- |
| 0 | `<BOS>` | `i` |
| 1 | `<BOS> i` | `like` |
| 2 | `<BOS> i like` | `tea` |
| 3 | `<BOS> i like tea` | `<EOS>` |

The full input can be processed in parallel, with a **causal mask** blocking positions to the right of each row. Thus row 2 cannot read `tea` at position 3. **Teacher forcing** uses the observed prefix for each row. Count training collects the observed transitions directly. Neural training computes gradients from the scored rows and updates weights. When using a model API, check where the label shift occurs, since shifting twice would score the wrong target.

### Deriving the loss and perplexity

Maximizing the product of target probabilities also maximizes its log because log is increasing. The log turns the product into a sum and prevents long products from underflowing during accumulation. Flip the sign to obtain a minimization objective and divide by the number $`N`$ of scored targets:

```math
L=-\frac{1}{N}\sum_{t\in S}\ln p_\theta(x_t\mid x_{\lt t}),\qquad N=|S|.
```

Here $`S`$ is the set of scored positions. For a row with target ID $`y`$, cross-entropy is $`-\sum_i q_i\ln p_i`$ where the label distribution $`q`$ puts all its mass on $`y`$. Only $`-\ln p_y`$ remains. For continuation-only evaluation, prompt tokens still supply context but are omitted from $`S`$. Omit padding from both loss and denominator. Across a dataset, sum losses and divide by the total number of scored tokens. Averaging sentence means would give each sentence equal weight even if one has ten times fewer targets.

For `tea <EOS>` after `i like`, the losses are $`-\ln(3/8)\approx0.980829`$ and $`-\ln(3/7)\approx0.847298`$. Their mean is about $`0.914064`$ nats, the unit for natural logarithms. **Perplexity** is $`e^L=1/\sqrt{9/56}\approx2.494438`$, the reciprocal of the geometric mean target probability. If each row were uniform over five tokens, every target would have probability $`1/5`$ and perplexity would be 5. Compare perplexities on the same held-out data, tokenizer, and scoring rules, including boundary markers. This small training-set demonstration checks arithmetic. Held-out scoring estimates prediction quality on new text, and a separate task evaluation is needed for outcomes such as factual accuracy.

## 4. Generation

Inference uses fixed model parameters. To generate, compute the row following the prompt, choose a token, and append it to the prefix. Repeat until EOS or an external condition such as a token limit. A limit of one token after `i like` returns only `tea` under greedy decoding. A larger limit allows the next step, whose highest-probability token is EOS. The lab returns EOS explicitly and includes it in the limit.

**Greedy decoding** picks the highest probability at each step. **Sampling** draws according to the next-token distribution, so it can choose `coffee` after `i like` with probability $`2/8`$ in our baseline. Consider a separate two-step example with first-token probabilities $`0.6`$ and $`0.4`$. If the best second-step probabilities under those branches are $`0.5`$ and $`0.9`$, their best two-token paths score $`0.30`$ and $`0.36`$. Greedy selects the first branch and never visits the second. In either strategy a wrong token can change every later prediction because generated prefixes replace the observed prefixes used in training and evaluation.

## 5. Integrated lab

Run these commands from this lesson’s directory with Python 3.10 or later. [Bigram implementation](bigram.py) · [Tests](test_bigram.py)

```bash
python3 bigram.py
python3 -m unittest -v test_bigram
```

Follow the data through the code. The constructor splits each sentence and counts its boundary-to-boundary transitions. `distribution(["i", "like"])` selects the `like` row and assigns `tea` probability `0.375`. `log_probability` reads that entry, appends `tea`, reads the EOS entry of the new row, and sums their logs. The script exponentiates the sum for continuation probability and uses the two target tokens for the mean. `generate` uses those same rows for greedy choices. On ties it keeps the first candidate in the sorted vocabulary.

```text
Continuation probability: 0.160714
Mean NLL: 0.914064 nats
Perplexity: 2.494438
Greedy continuation: tea <EOS>
```

Change alpha to 0.1 in a scratch session. After `like`, the unseen EOS transition falls from $`1/8`$ to $`0.1/3.5`$, while `tea` rises from $`3/8`$ to $`2.1/3.5`$. Then fit a new model on `i like tea` and `you like coffee`. Both two-word prefixes select the exact same `like` row, so both give each beverage $`2/8`$ with alpha 1 and a six-token vocabulary. A model with two tokens of history could separate the two cases, at the cost of fewer observations per history. As an extension, implement sampling with a seeded random generator and check normalization, empirical frequencies at a fixed prefix, EOS handling, and the token budget separately.

## Final summary

Tokenization defines the vocabulary and prediction units. The causal model assigns one distribution per prefix and the chain rule joins these distributions into continuation scores. Counts and neural logits provide different ways to build the conditional rows. Training scores shifted labels under observed prefixes. Evaluation aggregates losses over exactly the scored tokens. Generation selects tokens and creates its own prefixes, which makes decoding behavior a separate part of the system to test.

## Knowledge checks and interview

1. The target probabilities for two continuation tokens are 0.5 and 0.2. Find the continuation probability, mean NLL and perplexity.
2. Given `<BOS> red kite <EOS>`, which input row should predict `kite`? What future token would leak without a causal mask?
3. In English, explain how you would investigate implausibly low training loss and why a fluent factual error can still have high probability.
4. Run the tests, then explain how the bigram test for last-token context exposes the model assumption. Design a new corpus that shows its practical cost.

<details>
<summary>Check your reasoning</summary>

1. The product is 0.1. Mean NLL is $`-\ln(0.1)/2\approx1.1513`$ nats and perplexity is $`\sqrt{10}\approx3.1623`$.
2. The row at `red` predicts `kite`. Without the mask it could read `kite` at the next input position.
3. Inspect a concrete input/label alignment and the attention mask, check train/evaluation overlap, and recompute the loss and scored-token count. The objective rewards likely language under the data and context, so check factual claims against evidence.
4. The test compares prefixes with the same last word and expects equal distributions. The two-speaker corpus above makes the cost visible, since both speakers receive the same beverage probabilities despite different observed preferences. Construct a fresh case before advancing.

</details>

[More interview questions and answers](Interview-Answers.md#lesson-01)

## Primary references

- For count-model limitations and shared representations, read the introduction of [Bengio et al., A Neural Probabilistic Language Model](https://jmlr.org/papers/v3/bengio03a.html).
- For the left-to-right objective and model output, read Section 3.1 of [Radford et al., Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf).
- For decoder causal masking and vocabulary projection in the original encoder–decoder Transformer, read Sections 3.1 and 3.4 of [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762).

[Chapter index](README.md) · [Next — Tokenization](02-Tokenization.md)
