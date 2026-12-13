# 14 · 并行计算基础

[English](14-Parallel-Computing-Fundamentals.md) · [简体中文](14-Parallel-Computing-Fundamentals.CN.md) · [目录](README.CN.md) · [← 性能测量与剖析](13-Performance-Measurement-and-Profiling.CN.md) · [算术强度与 Roofline →](15-Arithmetic-Intensity-and-Roofline.CN.md)

## 问题与先修

工作量（work）是计算图中的操作总量，跨度（span）是最长依赖链。增加工作单元可减少每个单元分摊的工作，但更改算法前无法缩短真实依赖链。

先修阅读 · [性能测量与剖析](13-Performance-Measurement-and-Profiling.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：八个工作单元能把八叶归约缩短到三步以内吗？

## 推导与手算实例

每步 p 个工作单元最多完成 p 个单位操作，得到工作量下界。依赖链上的每个操作都要等待前项，得到跨度下界。两者同时成立，因此取最大值。通信、同步和负载失衡可使实际耗时更长。

用平衡二叉树求八数之和需七次加法、三层。四个工作单元至少三步，分别执行四、二、一次加法即可达到；串行链要七步。

```math
T_p\ge\max(W/p,D)
```

```math
W=4+2+1=7,\quad D=3,\quad T_4\ge\max(7/4,3)=3
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def reduction_stages(n):
    stages=[]
    while n>1:
        stages.append(n//2)
        n=(n+1)//2
    return stages

print(reduction_stages(8))
```

## 对照实验与工程含义

尝试七个叶子，将未配对项带到下一层。检查加法总数是否为 n−1，并验证非二次幂输入也能终止。

```python
print(reduction_stages(7))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_reduction_stages_baseline test_examples.WorkedExamples.test_reduction_stages_intervention
```

## 英文面试与独立检查

**独立练习。** 八个工作单元能把八叶归约缩短到三步以内吗？

Why can parallel reduction change floating-point results?

并行归约为何可能改变浮点结果？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-14)

[一手资料](https://cilk.mit.edu/)
