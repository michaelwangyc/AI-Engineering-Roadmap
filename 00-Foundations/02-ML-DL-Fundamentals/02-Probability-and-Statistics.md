# 02 · Probability and Statistics

[English](02-Probability-and-Statistics.md) · [简体中文](02-Probability-and-Statistics.CN.md) · [Index](README.md) · [← Linear Algebra for AI](01-Linear-Algebra.md) · [Numerical Computing →](03-Numerical-Computing.md)

## Problem and prerequisites

Conditional probability changes the population in the denominator. A classifier alert selects a different population from incoming requests. Use joint probabilities to compute the composition of the selected group.

Prerequisite reading · [Linear Algebra for AI](01-Linear-Algebra.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. At a 2% defect rate with unchanged detector rates, construct the four cells for 10,000 requests. Then halve false alarms and compute the change in precision.

## Derivation and worked example

Draw the joint outcome table first. The numerator counts defective alerts, the denominator counts every alert. Multiplying a conditional rate by its group's prior converts two rates with different denominators into masses on the same population. This conversion is why simply averaging sensitivity and false-alarm rate gives the wrong posterior.

Among 1000 requests, 10 are defective. Nine trigger alarms, as do 99 healthy requests. Precision is 9/108 even though sensitivity is 90%.

```math
P(D\mid A)=\frac{P(A\mid D)P(D)}{P(A\mid D)P(D)+P(A\mid \neg D)P(\neg D)}
```

```math
P(D,A)=0.01(0.9)=0.009,\quad P(A)=0.009+0.99(0.1)=0.108,\quad P(D\mid A)=1/12
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import statistics

def posterior(prior, sensitivity, false_alarm):
    positive = prior * sensitivity
    return positive / (positive + (1-prior)*false_alarm)

print(posterior(.01,.9,.1))
```

## Controlled experiment and engineering implications

Increase the prior from .01 to .5 while keeping both conditional rates fixed. In a population of 1000, expect 450 true alarms and 50 false alarms. The same detector now sends a much more informative alert.

```python
print(posterior(.5,.9,.1))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_posterior_baseline test_examples.WorkedExamples.test_posterior_intervention
```

## Interview and independent check

**Independent exercise.** At a 2% defect rate with unchanged detector rates, construct the four cells for 10,000 requests. Then halve false alarms and compute the change in precision.

Why does deployment prevalence affect precision?

[Answer and engineering trade-off](Interview-Answers.md#lesson-02)

[Primary reading](https://docs.python.org/3/library/statistics.html)
