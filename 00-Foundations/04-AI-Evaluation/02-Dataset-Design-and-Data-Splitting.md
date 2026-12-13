# 02 · Dataset Design and Data Splitting

[English](02-Dataset-Design-and-Data-Splitting.md) · [简体中文](02-Dataset-Design-and-Data-Splitting.CN.md) · [Index](README.md) · [← Evaluation Fundamentals](01-Evaluation-Fundamentals.md) · [Classification and Regression Metrics →](03-Classification-and-Regression-Metrics.md)

## Problem and prerequisites

Independence must match the deployment question. Documents from the same source, templated variants and repeated users can link train and test rows. Split by source or time before generating derived examples.

Prerequisite reading · [Evaluation Fundamentals](01-Evaluation-Fundamentals.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Which split tests transfer to later visits from already known users?

## Derivation and worked example

Write down the generation graph from original entity to source record and derived examples. The split belongs upstream of operations that can copy source-specific signals across partitions. For forecasting, also enforce a time cutoff on feature availability and labels. A feature finalized after the prediction time is a leak even if entity sets are disjoint.

Rows A1,A2,B1,B2 belong to two users. A row split A1,B1 versus A2,B2 shares both users. Holding out all B records has zero shared users and measures transfer to an unseen user.

```math
G_{train}\cap G_{test}=\varnothing
```

```math
\{A,B\}\cap\{A,B\}=\{A,B\},\qquad\{A\}\cap\{B\}=\varnothing
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def overlap(train_groups,test_groups):
    return len(set(train_groups).intersection(test_groups))

print(overlap(['A','B'],['A','B']))
```

## Controlled experiment and engineering implications

Assign entire subjects to splits. Verify both train/test disjointness and whether the test contains enough independent subjects. Zero overlap alone does not prove representativeness.

```python
print(overlap(['A','A'],['B','B']))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_overlap_baseline test_examples.WorkedExamples.test_overlap_intervention
```

## Interview and independent check

**Independent exercise.** Which split tests transfer to later visits from already known users?

Can a deduplicated random split still leak?

[Answer and engineering trade-off](Interview-Answers.md#lesson-02)

[Primary reading](https://scikit-learn.org/stable/modules/cross_validation.html)
