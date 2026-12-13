# 04 · Language Model Evaluation

[English](04-Language-Model-Evaluation.md) · [简体中文](04-Language-Model-Evaluation.CN.md) · [Index](README.md) · [← Classification and Regression Metrics](03-Classification-and-Regression-Metrics.md) · [Task Success Metrics →](05-Task-Success-Metrics.md)

## Problem and prerequisites

Token-level evaluation scores the probability given to observed continuations. Pool negative log probabilities by scored token count. Equal weighting of per-document perplexity gives a different quantity and obscures length differences.

Prerequisite reading · [Classification and Regression Metrics](03-Classification-and-Regression-Metrics.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. If a padding token with probability one is counted, how is perplexity biased?

## Derivation and worked example

Multiply conditional token probabilities to score a sequence. Taking the negative logarithm turns the product into an additive total. Dividing by scored token count produces mean surprisal; exponentiation expresses it as an effective branching factor. Mask padding and prompt-only labels consistently before counting tokens.

One document has one target at probability .5; another has three at .25. Total negative log likelihood is 7 ln 2. Dividing by four targets and exponentiating gives 2^(7/4), approximately 3.364.

```math
\mathrm{PPL}=\exp\left(\frac{\sum_d NLL_d}{\sum_d T_d}\right)
```

```math
-\log(0.5\times0.25^3)=7\log2,\qquad \exp(7\log2/4)=2^{7/4}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import math
import statistics

def pooled_ppl(probabilities):
    return math.exp(statistics.mean(-math.log(p) for p in probabilities))

print(pooled_ppl([.5,.25,.25,.25]))
```

## Controlled experiment and engineering implications

Keep the per-token probability constant. The geometric-mean inverse equals four regardless of document boundaries. Splitting a document must not alter the score when the scored conditionals are held fixed.

```python
print(pooled_ppl([.25,.25,.25]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_pooled_ppl_baseline test_examples.WorkedExamples.test_pooled_ppl_intervention
```

## Interview and independent check

**Independent exercise.** If a padding token with probability one is counted, how is perplexity biased?

Why is perplexity across tokenizers hard to compare?

[Answer and engineering trade-off](Interview-Answers.md#lesson-04)

[Primary reading](https://huggingface.co/docs/transformers/perplexity)
