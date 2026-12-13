# 08 · 优化与梯度下降

[English](08-Optimization-and-Gradient-Descent.md) · [简体中文](08-Optimization-and-Gradient-Descent.CN.md) · [目录](README.CN.md) · [← 损失函数](07-Loss-Functions.CN.md) · [神经网络与反向传播 →](09-Neural-Networks-and-Backpropagation.CN.md)

## 问题与先修

梯度下降（gradient descent）沿导数反方向移动。在二次目标上梯度大小与曲率成比例，稳定性由学习率乘曲率决定。多维情况下最大曲率限制共用步长。

先修阅读 · [损失函数](07-Loss-Functions.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：曲率四时，求让迭代交替变号且距离逐步减半的学习率。

## 推导与手算实例

把二次函数导数代入下降更新，再提出旧权重。反复更新会将同一乘数提升到迭代次数的幂。若乘数为负，参数每步跨过最小值；距离是否缩小取决于其绝对值。一般目标的曲率是局部量，会沿路径变化。

曲率为 4 时学习率 .25 一步到零。.6 时乘数为 −1.4，从一出发两步到 1.96，符号来回变化且发散。

```math
L(w)=aw^2/2,\quad w_{t+1}=(1-\eta a)w_t
```

```math
w_2=(1-0.6\times4)^2w_0=(-1.4)^2=1.96
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def descent(w, curvature, rate, steps):
    for _ in range(steps):
        w -= rate*curvature*w
    return w

print(descent(1,4,.6,2))
```

## 对照实验与工程含义

尝试边界学习率 .5。幅度保持一，符号振荡。仅监控相邻目标值变化的停止规则可能错误宣布收敛。

```python
print(descent(1,4,.5,2))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_descent_baseline test_examples.WorkedExamples.test_descent_intervention
```

## 英文面试与独立检查

**独立练习。** 曲率四时，求让迭代交替变号且距离逐步减半的学习率。

Which learning rates make this quadratic converge?

什么学习率能使该二次目标收敛？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-08)

[一手资料](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html)
