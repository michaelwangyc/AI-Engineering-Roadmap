# CPU experiment results · CPU 实验记录

Python 3.12.0, Darwin arm64. Deterministic calculations, one run per condition. Systems timings computed from input parameters are analytical predictions. No hardware latency was benchmarked.

```text
01 baseline 0.86
01 intervention 0.725
02 baseline 2
02 intervention 0
03 baseline 0.6666666666666666
03 intervention 1.0
04 baseline 3.363585661014858
04 intervention 4.0
05 baseline 0.3333333333333333
05 intervention 1
06 baseline 0.125
06 intervention 1.0
07 baseline 0.7224598312333834
07 intervention 0.9630051925239981
08 baseline 0.25
08 intervention 0
09 baseline 19.0
09 intervention 55.0
10 baseline (5.0, 4.0, 0.15)
10 intervention (5.0, 3.0, 0.2)
11 baseline (2, 1)
11 intervention (0, 0)
12 baseline 2
12 intervention 0
13 baseline 0.6666666666666666
13 intervention 0.6666666666666666
```

```text
Ran 28 tests in 0.001s

OK
```

## End-to-end experiment · 综合实验

Use 40 synthetic group-level outcome pairs. Resample paired groups with replacement using seed 17. The 2.5th and 97.5th percentiles of 5000 resampled mean differences illustrate sampling uncertainty under an independent-group assumption. The synthetic groups do not establish an effect on real traffic.

使用 40 组合成的组级配对结果，种子 17，按组有放回重采样。5000 次均值差的第 2.5 和第 97.5 百分位展示独立群组假设下的抽样不确定性。合成结果不能证明真实流量上的效应。

[paired_experiment.py](paired_experiment.py)

```text
groups=40, fixes/losses=(16, 8), delta=0.200
5000 paired resamples, seed 17, percentile interval=[-0.025, 0.425]
```
