# 14 · Implementation Experiments and Interview

[English](14-Implementation-Experiments-and-Interview.md) · [简体中文](14-Implementation-Experiments-and-Interview.CN.md) · [Index](README.md) · [← ML Evaluation](13-ML-Evaluation.md)

## Problem and prerequisites

Build a train-only baseline and challenge it with a shifted held-out distribution. Freeze the predictor before inspecting test labels. An end-to-end check should cover fitting, scoring and the split boundary.

Prerequisite reading · [ML Evaluation](13-ML-Evaluation.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Shift both training and test labels by ten. Which prediction and error quantities change?

## Derivation and worked example

Separate model fitting from measurement in the program interface. The fitting stage sees a vector of training targets and returns a scalar. Scoring then uses the scalar on each held-out example. A good integration test can mutate test labels and require the stored predictor to remain fixed while the loss changes.

Training labels [1,2,3] give prediction 2. Held-out [3,5] give errors 1 and 3, hence MSE 5. Fitting on held-out labels would yield prediction 4 and the misleading value 1.

```math
\mathrm{MSE}_{test}=n^{-1}\sum_i(y_i-\bar y_{train})^2
```

```math
\bar y_{train}=2,\qquad [(3-2)^2+(5-2)^2]/2=5
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import statistics

def evaluate_constant(train,test):
    prediction=statistics.mean(train)
    return statistics.mean((y-prediction)**2 for y in test)

print(evaluate_constant([1,2,3],[3,5]))
```

## Controlled experiment and engineering implications

Deliberately fit on the test labels and compare with the clean run. This negative control quantifies the direction of leakage in this dataset. Keep it clearly labeled when reporting the result.

```python
print(evaluate_constant([3,5],[3,5]))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_evaluate_constant_baseline test_examples.WorkedExamples.test_evaluate_constant_intervention
```

## Interview and independent check

**Independent exercise.** Shift both training and test labels by ten. Which prediction and error quantities change?

How would you defend a claimed improvement?

[Answer and engineering trade-off](Interview-Answers.md#lesson-14)

[Primary reading](https://scikit-learn.org/stable/common_pitfalls.html)

## End-to-end lab

[train_experiment.py](train_experiment.py) · [Results / 实测结果](Results.md)

```bash
python3 train_experiment.py
```
