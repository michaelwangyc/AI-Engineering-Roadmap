# 05 · Supervised and Unsupervised Learning

[English](05-Supervised-and-Unsupervised-Learning.md) · [简体中文](05-Supervised-and-Unsupervised-Learning.CN.md) · [Index](README.md) · [← Machine Learning Fundamentals](04-Machine-Learning-Fundamentals.md) · [Generalization Bias and Variance →](06-Generalization-Bias-and-Variance.md)

## Problem and prerequisites

Supervised objectives compare predictions with supplied targets. In clustering the assignment is latent. Lloyd iteration alternates nearest-center assignment with mean updates. Each step minimizes squared distance over one set of variables while holding the other fixed.

Prerequisite reading · [Machine Learning Fundamentals](04-Machine-Learning-Fundamentals.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Starting from centers 1 and 9, add one observation at 100. Predict the first update before reassigning any points.

## Derivation and worked example

For a fixed assignment, take the derivative with respect to one center. Only points assigned to that center contribute. Setting the derivative to zero gives their mean. Conversely, with fixed centers the objective separates by point, so choosing the closest center minimizes each term. Neither argument guarantees the best joint solution across all initializations.

With data 0,2,8,10 and centers 0,10, each pair goes to its nearer center. Moving centers to 1 and 9 cuts the objective from 8 to 4.

```math
J=\sum_i (x_i-\mu_{z_i})^2
```

```math
J_{old}=0^2+2^2+2^2+0^2=8,\qquad J_{new}=4(1^2)=4
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def clustering_loss(xs, centers):
    return sum(min((x-c)**2 for c in centers) for x in xs)

print(clustering_loss([0,2,8,10],[1,9]))
```

## Controlled experiment and engineering implications

Keep assignments fixed and compare the objective before and after moving centers. The decrease follows from the sample mean minimizing squared error within each cluster. A tie in distance needs a deterministic assignment rule.

```python
print(clustering_loss([0,2,8,10],[0,10]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_clustering_loss_baseline test_examples.WorkedExamples.test_clustering_loss_intervention
```

## Interview and independent check

**Independent exercise.** Starting from centers 1 and 9, add one observation at 100. Predict the first update before reassigning any points.

Does a smaller objective establish more meaningful categories?

[Answer and engineering trade-off](Interview-Answers.md#lesson-05)

[Primary reading](https://scikit-learn.org/stable/modules/clustering.html)
