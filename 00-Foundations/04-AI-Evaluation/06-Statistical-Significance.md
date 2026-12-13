# 06 · Statistical Significance

[English](06-Statistical-Significance.md) · [简体中文](06-Statistical-Significance.CN.md) · [Index](README.md) · [← Task Success Metrics](05-Task-Success-Metrics.md) · [Confidence Intervals →](07-Confidence-Intervals.md)

## Problem and prerequisites

A null distribution describes variation under a specified hypothesis. With paired outcomes whose signs are exchangeable under the null, enumerate sign flips of nonzero differences. The p-value counts results at least as extreme under a prespecified statistic.

Prerequisite reading · [Task Success Metrics](05-Task-Success-Metrics.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. With six discordant pairs all in one direction, compute the exact two-sided sign-test value.

## Derivation and worked example

Under a symmetric null a discordant pair favors either system with probability one half. With independent pairs, the number of wins follows a binomial distribution. Count both tails by absolute deviation from an even split. Ties supply no sign information and are excluded from this conditional test, but still belong in overall effect-size reporting.

Four independent discordant pairs all favor B. Of 16 sign patterns, two are equally extreme in absolute win imbalance, giving two-sided p=.125. Direction alone is weak evidence at this sample size.

```math
p=\#\{s:|T_s|\ge |T_{obs}|\}/2^n
```

```math
p_{two}=2\binom{4}{4}/2^4=2/16=0.125
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import math

def sign_p(wins,losses):
    n=wins+losses
    return sum(math.comb(n,k) for k in range(n+1) if abs(2*k-n)>=abs(wins-losses))/2**n

print(sign_p(4,0))
```

## Controlled experiment and engineering implications

Balance wins and losses while keeping the discordant sample size fixed. Every permutation is at least as extreme as the observed zero imbalance. The test has no directional evidence.

```python
print(sign_p(2,2))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_sign_p_baseline test_examples.WorkedExamples.test_sign_p_intervention
```

## Interview and independent check

**Independent exercise.** With six discordant pairs all in one direction, compute the exact two-sided sign-test value.

Does a small p-value show a large improvement?

[Answer and engineering trade-off](Interview-Answers.md#lesson-06)

[Primary reading](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)
