# 11 · 自动微分

[English](11-Automatic-Differentiation.md) · [简体中文](11-Automatic-Differentiation.CN.md) · [目录](README.CN.md) · [← 深度学习架构](10-Deep-Learning-Architectures.CN.md) · [训练稳定性 →](12-Training-Stability.CN.md)

## 问题与先修

前向模式自动微分（forward-mode AD）在每个基本运算中传播原值及方向导数。乘积法则给出二元组更新。一次传播得到一个输入方向；多参数标量损失适合反向模式。

先修阅读 · [深度学习架构](10-Deep-Learning-Architectures.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：将切向种子置零。解释为何所得结果不能说明梯度本身为零。

## 推导与手算实例

把沿输入方向扰动的值表示为常数项和一阶项。两个展开式相乘得到一个常数项、两个一阶乘积以及一个二阶项。舍去二阶项正好得到对偶乘法规则。尽管实验只用一个标量，切向也可表示向量方向。

令 x=3、切向量为 1。平方得到 (9,6)，再乘 x 得 (27,27)。将切向量改为 2 会让导数翻倍，原值保持不变。

```math
(a,\dot a)(b,\dot b)=(ab,a\dot b+b\dot a)
```

```math
(3,1)^2=(9,6),\qquad (9,6)(3,1)=(27,9+18)=(27,27)
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def dual_product(a,b):
    x,dx=a
    y,dy=b
    return x*y, x*dy+y*dx

print(dual_product(dual_product((3,1),(3,1)),(3,1)))
```

## 对照实验与工程含义

切向种子翻倍。原值仍为 27，切向变为 54。即使原函数非线性，方向导数对种子也具有线性。

```python
print(dual_product(dual_product((3,2),(3,2)),(3,2)))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_dual_product_baseline test_examples.WorkedExamples.test_dual_product_intervention
```

## 英文面试与独立检查

**独立练习。** 将切向种子置零。解释为何所得结果不能说明梯度本身为零。

How does this differ from finite differences?

这和有限差分有什么区别？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-11)

[一手资料](https://docs.pytorch.org/tutorials/intermediate/forward_ad_usage.html)
