# 09 · 神经网络与反向传播

[English](09-Neural-Networks-and-Backpropagation.md) · [简体中文](09-Neural-Networks-and-Backpropagation.CN.md) · [目录](README.CN.md) · [← 优化与梯度下降](08-Optimization-and-Gradient-Descent.CN.md) · [深度学习架构 →](10-Deep-Learning-Architectures.CN.md)

## 问题与先修

共享参数可通过多条路径影响损失。反向传播（backpropagation）把每次使用产生的链式法则贡献相加。批次的损失归约方式决定传给优化器的梯度尺度。

先修阅读 · [优化与梯度下降](08-Optimization-and-Gradient-Descent.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：把 x 置零，预测任意 w 的梯度，并解释此样例提供的训练信息。

## 推导与手算实例

暂时把权重的两次使用视为两个独立变量。对外层副本和内层副本的偏导分别为隐藏值与外层权重乘输入。将副本绑定意味着两者一起变化，导数应相加。序列中多次复用同一嵌入行时也必须累积梯度。

令 w=3、x=2，则 h=6、y=18。只对最后一次使用求导得到 6，内层使用再贡献 6。对共享参数作中心差分可以同时检查两条路径。

```math
h=wx,\quad y=wh,\quad \partial y/\partial w=h+w x
```

```math
\frac{d}{dw}[w(wx)]=(wx)+w(x)=6+6=12
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def shared_derivative(w,x,h=.0001):
    def forward(v):
        return v*(v*x)
    return (forward(w+h)-forward(w-h))/(2*h)

print(shared_derivative(3,2))
```

## 对照实验与工程含义

权重取负。前向值不变，但导数变号。两个符号都测试能发现反向传播误用绝对值的错误。

```python
print(shared_derivative(-3,2))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_shared_derivative_baseline test_examples.WorkedExamples.test_shared_derivative_intervention
```

## 英文面试与独立检查

**独立练习。** 把 x 置零，预测任意 w 的梯度，并解释此样例提供的训练信息。

What if one parameter use is detached?

若一次参数使用被 detach 会怎样？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-09)

[一手资料](https://doi.org/10.1038/323533a0)
