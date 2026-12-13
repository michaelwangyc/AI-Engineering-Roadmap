# 12 · 训练稳定性

[English](12-Training-Stability.md) · [简体中文](12-Training-Stability.CN.md) · [目录](README.CN.md) · [← 自动微分](11-Automatic-Differentiation.CN.md) · [机器学习评估 →](13-ML-Evaluation.CN.md)

## 问题与先修

雅可比矩阵连乘可放大梯度。全局范数裁剪（global norm clipping）在欧氏范数超过阈值时缩放整个梯度。在普通 SGD 下保留方向并限制更新幅度。

先修阅读 · [自动微分](11-Automatic-Differentiation.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：用相同上限计算 [6,8] 的步长。梯度翻倍后 SGD 更新是否翻倍？

## 推导与手算实例

若范数超限，求一个正乘数使新范数等于上限。欧氏范数的齐次性给出乘数为上限除以旧范数；否则取一。逐元素裁剪对各分量使用不同倍数，可能改变方向。自适应优化器的实际参数步长还依赖矩估计。

梯度 [3,4] 范数为 5，阈值 2 时乘 .4 得 [1.2,1.6]。学习率 .1 对应参数步长范数 .2。零向量需单独处理。

```math
g'=g\min(1,c/\|g\|_2)
```

```math
\sqrt{3^2+4^2}=5,\qquad (2/5)[3,4]=[1.2,1.6]
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import math

def clip_gradient(g,limit):
    norm=math.hypot(*g)
    scale=min(1,limit/norm) if norm else 1
    return [x*scale for x in g]

print(clip_gradient([3,4],2))
```

## 对照实验与工程含义

使用精确零梯度。若直接除以其范数会产生无效值。再试一个低于阈值的梯度，验证此时裁剪不生效。

```python
print(clip_gradient([0,0],2))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_clip_gradient_baseline test_examples.WorkedExamples.test_clip_gradient_intervention
```

## 英文面试与独立检查

**独立练习。** 用相同上限计算 [6,8] 的步长。梯度翻倍后 SGD 更新是否翻倍？

When should mixed-precision training unscale gradients?

混合精度训练应何时还原梯度尺度？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-12)

[一手资料](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
