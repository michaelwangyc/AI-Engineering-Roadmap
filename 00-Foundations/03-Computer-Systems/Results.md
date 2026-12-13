# CPU experiment results · CPU 实验记录

Python 3.12.0, Darwin arm64. Deterministic calculations, one run per condition. Systems timings computed from input parameters are analytical predictions. No hardware latency was benchmarked.

```text
01 baseline 0.8
01 intervention 0.5
02 baseline 11
02 intervention 4
03 baseline 3.1
03 intervention 1.0
04 baseline 8
04 intervention 1
05 baseline 28685
05 intervention 20479
06 baseline [8, 10]
06 intervention [2, 10]
07 baseline 120
07 intervention 105
08 baseline 1
08 intervention 2
09 baseline 16
09 intervention 40
10 baseline 0.007
10 intervention 0.005
11 baseline 1
11 intervention 0
12 baseline 2.0
12 intervention 32.0
13 baseline 1.6666666666666667
13 intervention 1.0
14 baseline [4, 2, 1]
14 intervention [3, 2, 1]
15 baseline 40
15 intervention 100
16 baseline 0.023
16 intervention 0.013000000000000001
```

```text
Ran 33 tests in 0.001s

OK
```

## Measured CPU traversal · CPU 遍历实测

[Run the benchmark](profile_cpu.py). The two orders traverse identical values and use the same number of NumPy reductions. The transpose is a view. Strided loads and reduction implementation both affect timings. The results are local wall-clock measurements; cache misses were not counted.

两种顺序读取相同数据，执行相同次数的 NumPy 归约，转置仅创建视图。跨步访问与归约实现都会影响耗时。下列数据为本机墙钟测量，未采集缓存未命中事件。

```text
arm64 Darwin 25.5.0 3.12.0 2.2.6
2048 x 2048 float64, 2 warm-ups per order, 11 measured pairs, wall-clock ms
rows median ms 2.232 range ms 2.136 2.479
columns median ms 15.838 range ms 15.672 16.419
```
