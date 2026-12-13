# CPU experiment results · CPU 实验记录

Python 3.12.0, Darwin arm64. Deterministic calculations, one run per condition. Systems timings computed from input parameters are analytical predictions. No hardware latency was benchmarked.

```text
02 baseline 0.08333333333333333
02 intervention 0.9
03 baseline 1000.6931471805599
03 intervention 0.6931471805598903
04 baseline 4.666666666666667
04 intervention 760.6666666666666
05 baseline 4
05 intervention 8
06 baseline 2
06 intervention 1
07 baseline 12
07 intervention 9
08 baseline 1.96
08 intervention 1.0
09 baseline 12.000000000025324
09 intervention -12.000000000025324
10 baseline [1, 1]
10 intervention [2, 3, 4]
11 baseline (27, 27)
11 intervention (27, 54)
12 baseline [1.2000000000000002, 1.6]
12 intervention [0, 0]
13 baseline 0.5
13 intervention 0.5
14 baseline 5
14 intervention 1
```

```text
Ran 29 tests in 0.027s

OK
```

## End-to-end experiment · 综合实验

Train on 192 synthetic observations and evaluate on 64 held-out observations. The seeded data have a linear conditional mean and Gaussian noise. Compare two learning rates with fixed initialization and 400 updates. The stable fit is checked against the closed-form optimum. The high-rate run illustrates an unstable step.

用 192 个合成观测训练，在留出的 64 个观测上评估。固定种子，数据服从线性条件均值加高斯噪声。固定初始化与 400 次更新，比较两个学习率。稳定拟合与闭式最优解核对，过大学习率展示失稳。

[train_experiment.py](train_experiment.py)

```text
rate=0.1, validation MSE=0.0075412896, norm=2.227199
rate=3.0, validation MSE=2.2589512e+241, norm=4.737738e+120
Stable fit matches training-only least-squares reference.
```
