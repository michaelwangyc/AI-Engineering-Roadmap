# 03 · Classification and Regression Metrics

[English](03-Classification-and-Regression-Metrics.md) · [简体中文](03-Classification-and-Regression-Metrics.CN.md) · [Index](README.md) · [← Dataset Design and Data Splitting](02-Dataset-Design-and-Data-Splitting.md) · [Language Model Evaluation →](04-Language-Model-Evaluation.md)

## Problem and prerequisites

Classification counts distinguish false alarms from missed positives. A threshold moves the operating point. Regression errors retain magnitude, so MAE has target units and RMSE emphasizes large residuals. Select metrics in the units of the decision.

Prerequisite reading · [Dataset Design and Data Splitting](02-Dataset-Design-and-Data-Splitting.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. Double the magnitude of every regression residual. How do MAE, MSE and RMSE change?

## Derivation and worked example

Precision divides true positives by positive predictions; recall divides the same numerator by actual positives. Taking their harmonic mean and clearing denominators gives the count formula. True negatives drop out, so adding easy negatives leaves F1 unchanged. Precision can nevertheless shift across deployments if the mixture of negatives changes.

With 8 true positives, 2 false positives and 6 misses, precision is .8, recall is 4/7, and F1 is 2/3. For regression residuals [0,0,6], MAE is 2 and RMSE is √12.

```math
F_1=2TP/(2TP+FP+FN)
```

```math
P=8/10,\qquad R=8/14,\qquad F_1=16/(16+2+6)=2/3
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python
import math

def f1(tp,fp,fn):
    denominator=2*tp+fp+fn
    return 2*tp/denominator if denominator else math.nan

print(f1(8,2,6))
```

## Controlled experiment and engineering implications

Remove all mistakes while retaining positive examples. Precision, recall and F1 must all equal one. Then reason through the undefined empty-positive case separately.

```python
print(f1(8,0,0))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_f1_baseline test_examples.WorkedExamples.test_f1_intervention
```

## Interview and independent check

**Independent exercise.** Double the magnitude of every regression residual. How do MAE, MSE and RMSE change?

What if a slice contains no positives and no predictions?

[Answer and engineering trade-off](Interview-Answers.md#lesson-03)

[Primary reading](https://scikit-learn.org/stable/modules/model_evaluation.html)
