# 10 · 深度学习架构

[English](10-Deep-Learning-Architectures.md) · [简体中文](10-Deep-Learning-Architectures.CN.md) · [目录](README.CN.md) · [← 神经网络与反向传播](09-Neural-Networks-and-Backpropagation.CN.md) · [自动微分 →](11-Automatic-Differentiation.CN.md)

## 问题与先修

卷积（convolution）在位置间共享局部滤波器。复用减少参数量，并在远离边界时带来平移等变性。堆叠扩大感受野。注意力则用输入相关权重直接连接可见位置。

先修阅读 · [神经网络与反向传播](09-Neural-Networks-and-Backpropagation.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：核宽三、步幅一，堆叠两层。对十个输入推导最终感受野及输出大小。

## 推导与手算实例

宽度 k 的有效互相关最后一个窗口从 n−k 开始，共有 n−k+1 个输出。学习参数为 k 个，与序列长无关。叠加两个步幅为一的二点滤波器会产生三元素感受野。每位置使用独立权重的稠密层失去共享，通常需要更多观测来估计参数。

信号 [1,3,6,10] 和滤波器 [−1,1] 做有效互相关得到差分 [2,3,4]。再应用一次得到 [1,1]，第二层每个输出依赖三个原始样本。

```math
y_i=\sum_{j=0}^{k-1}w_j x_{i+j}
```

```math
[3-1,6-3,10-6]=[2,3,4],\qquad[3-2,4-3]=[1,1]
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def correlate(xs, weights):
    return [sum(a*b for a,b in zip(xs[i:],weights)) for i in range(len(xs)-len(weights)+1)]

print(correlate(correlate([1,3,6,10],[-1,1]),[-1,1]))
```

## 对照实验与工程含义

每项输入加十。差分滤波器权重和为零，因此各输出保持原值。这种不变性来自本例权重，并非所有卷积均有。

```python
print(correlate([11,13,16,20],[-1,1]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_correlate_baseline test_examples.WorkedExamples.test_correlate_intervention
```

## 英文面试与独立检查

**独立练习。** 核宽三、步幅一，堆叠两层。对十个输入推导最终感受野及输出大小。

Why can a boundary token behave differently?

边界 token 为何可能表现不同？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-10)

[一手资料](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html)
