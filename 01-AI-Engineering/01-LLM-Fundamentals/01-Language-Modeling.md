# Lesson 01 — Language Modeling & LLM Fundamentals

[简体中文](01-Language-Modeling.CN.md) · [Chapter index](README.md) · [Roadmap](../../ROADMAP.md)

By the end, you should be able to score a continuation, explain how next-token training differs from generation, and build a baseline that makes those ideas observable.

## From text to a prediction

A language model assigns probabilities to token sequences. A tokenizer turns text into tokens and maps them to integer IDs from a finite vocabulary. A token can represent a word, a fragment, a byte or a special marker. For the examples below we choose whitespace-separated words and use `<BOS>` and `<EOS>` as beginning and end markers.

A GPT-style causal LLM is a large neural language model. Its learned weights are numerical parameters shared across inputs. A forward pass maps prefix token IDs to a distribution over the next token. Each step conditions on the tokens available in its context window. The same text can have multiple plausible continuations, and adding tokens can change which ones are likely.

~~~mermaid
flowchart LR
    A[Text] --> B[Tokenizer]
    B --> C[Prefix token IDs]
    C --> D[Model forward pass]
    D --> E[Vocabulary logits]
    E --> F[Probabilities]
    F --> G[Choose a token]
    G -->|Append and repeat| C
~~~

## Score a sequence

Recall that $`P(a,b)=P(a)P(b\mid a)`$, where the bar means “given.” Repeated application gives the chain rule. If $`x_1,\ldots,x_T`$ are the tokens after an implied start marker, then

```math
p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{\lt t}).
```

Here $`\theta`$ denotes model parameters. Each conditional sums to one across the vocabulary. A continuation after a prompt uses the same product starting at its first new token, with the entire prompt in the initial prefix. Include an end marker when scoring a sequence that explicitly ends there.

Suppose a toy model is given `i like` and assigns `tea` probability $`2/3`$ and `coffee` probability $`1/3`$. After `i like tea`, it assigns `<EOS>` probability $`5/8`$. The probability of the specific continuation `tea <EOS>` given that prompt is $`(2/3)(5/8)=5/12`$. Multiplying by the probability of the prompt itself would instead score the combined sequence from the start. Using the same distribution twice would ignore the effect of the new token.

## From logits to probabilities

For a prefix, a neural model produces one score $`z_i`$ per vocabulary item. These scores are called logits. Softmax makes their exponentials sum to one after normalization.

```math
p_i=\frac{\exp(z_i-m)}{\sum_j\exp(z_j-m)},\qquad m=\max_j z_j.
```

The common factor $`\exp(-m)`$ cancels. Subtracting the maximum keeps the exponentials at most one and avoids overflow from large positive logits. For scores $`[\ln 2,0,0]`$, the relative weights are $`[2,1,1]`$, so the probabilities are $`[0.5,0.25,0.25]`$.

To connect this to the architecture, take one sequence with $`T`$ input tokens, hidden width $`d`$ and vocabulary size $`V`$. Embeddings turn the IDs into vectors. Causal Transformer layers mix information from permitted positions and yield a hidden-state matrix $`H\in\mathbb{R}^{T\times d}`$. An output projection $`W\in\mathbb{R}^{d\times V}`$ gives logits $`Z=HW\in\mathbb{R}^{T\times V}`$, omitting a possible bias. Row $`t`$ scores candidates for the token **after** the input at position $`t`$. Softmax normalizes each row across the vocabulary.

## Training and generation

During next-token training, text supplies its own labels. For `<BOS> i like tea <EOS>` the input is `<BOS> i like tea` and the target is `i like tea <EOS>`. The row built from `<BOS> i like` is scored against `tea`. A causal mask prevents the row from using `tea` or any later token as input. With all true prefixes available, a Transformer can compute these rows in parallel. Using the observed prefix for each prediction is called **teacher forcing**.

The sequence log-likelihood is the sum of the log-probabilities of the observed tokens, since the log of a product is a sum. Maximizing likelihood is equivalent to minimizing its negative. For $`N`$ scored tokens, mean negative log-likelihood is

```math
L=-\frac{1}{N}\sum_{t=1}^{N}\ln p_\theta(x_t\mid x_{\lt t}).
```

For a one-hot target, cross-entropy selects exactly this negative log-probability per row. Training updates the weights to reduce the average loss. An actual evaluation averages across scored tokens rather than averaging per-sequence means equally when lengths differ. Padding should contribute neither loss nor scored-token count.

For `tea <EOS>` in the earlier example the two negative log-probabilities are about $`0.4055`$ and $`0.4700`$ nats, for mean loss $`0.4377`$. Perplexity is $`\exp(L)`$, about $`1.5492`$. It is the inverse geometric mean of the probabilities assigned to the targets. A uniform distribution over $`V`$ tokens gives perplexity $`V`$. Compare token-level perplexity under the same tokenization, evaluation data and scoring rules.

During generation, choose a token from the final prefix row, append it, and repeat until a stop condition such as EOS or a token limit. Weights stay fixed. Greedy decoding chooses a maximum-probability token, while sampling draws a token according to a distribution. For instance, if a first branch has probability $`0.6`$ and its best ending has conditional probability $`0.5`$, its best complete path has probability $`0.30`$. A branch at $`0.4`$ with an ending at $`0.9`$ gives $`0.36`$. The best first step can lead to a worse complete sequence. During generation any earlier bad choice becomes part of the next prefix.

## Lab — Train a bigram baseline

Run [bigram.py](bigram.py) with Python 3.10 or later from this lesson's directory.

~~~sh
python3 bigram.py
python3 -m unittest -v test_bigram
~~~

The baseline estimates the distribution using only the last token. If $`C(u,v)`$ counts observed transitions and $`V`$ counts possible next tokens (including EOS and excluding BOS), add-$`\alpha`$ smoothing gives

```math
p(v\mid u)=\frac{C(u,v)+\alpha}{\sum_w C(u,w)+\alpha V}.
```

The corpus contains `i like tea` twice and `i like coffee` once. With $`\alpha=1`$, the count of `like → tea` is 2, the total after `like` is 3, and $`V=5`$. The resulting probability is $`3/8`$. The `tea → <EOS>` probability is $`3/7`$. These differ from the hand-picked probabilities in the theory example. The script scores the same two-token continuation given `i like` and generates greedily from that prompt. Greedy ties follow vocabulary order.

A table of counts works well for frequent adjacent pairs and is easy to inspect. Its fixed context can collapse distinct intents into one distribution, and rare transitions are sensitive to the smoothing setting. A neural causal model can use a longer context and share statistical strength through learned representations. It requires more computation and makes individual predictions harder to trace to specific examples.

1. Implement the smoothing formula from memory. Verify that every row sums to one and that a known-vocabulary token with no observed transition still receives positive probability.
2. Calculate the baseline's continuation probability and perplexity for `tea <EOS>` by hand, then compare against the script. Change $`\alpha`$ to $`0.1`$ and explain what happens to an unseen transition and to the confident prediction after `like`.
3. Train on `i like tea` and `you like coffee`. Compare the distributions after `i like` and `you like` and explain the equality. Sketch a baseline using the last two tokens, and name a case where this creates a sparsity problem.
4. Add a sampling decoder taking a seeded random generator. Test that the generated sequence stops at EOS or at the token limit. Inspect repeated draws from one fixed prefix before comparing full generated sequences.

## Interview questions

1. **What does an autoregressive LLM predict?** A conditional distribution over next-token IDs given the available prefix. Sequence probabilities follow by multiplying successive conditionals. Decoding chooses which continuation to produce.
2. **Why does the target shift by one position?** Each row should predict the token that follows its input prefix. An unshifted objective can reward copying the visible token. A right shift in labels or slicing logits and labels must preserve the intended alignment.
3. **How can you debug unusually low training loss?** Inspect an indexed input/target pair and verify the scored token count. With evaluation mode and dropout disabled, change a token strictly after a chosen row and check that the row's logits stay the same within numerical tolerance. A change suggests future information can reach that row.
4. **Why use log-probabilities for long sequences?** Products of many small numbers can underflow. Log-probabilities add, which also gives a convenient decomposition into per-token errors.
5. **Why can a fluent factual error receive high probability?** The objective rewards likely continuations under the learned distribution. A next-token probability measures plausibility under that model and prefix. Factual verification requires evidence about the claim.

## Exit check

Without the lesson open, factor a two-token continuation, compute its mean loss, and explain the input/target shift with a fresh three-word example. Run the lab tests and explain why two prefixes ending in the same word produce the same baseline predictions. Rework any missed item with a new example before moving to Lesson 02, which will examine how tokenizers choose the units that the model predicts. Later lessons derive attention, analyze the model head, and examine training and decoding in more depth.

## Primary references

- Bengio et al. (2003), [A Neural Probabilistic Language Model](https://jmlr.org/papers/v3/bengio03a.html). Read the introduction for sequence probabilities, n-grams and shared representations.
- Radford et al. (2018), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). Section 3.1 describes the left-to-right objective and output distribution.
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Sections 3.1 and 3.4 describe causal masking in the original encoder-decoder Transformer and the projection to vocabulary scores.
