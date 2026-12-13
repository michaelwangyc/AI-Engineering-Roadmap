# 07 · 置信区间

[English](07-Confidence-Intervals.md) · [简体中文](07-Confidence-Intervals.CN.md) · [目录](README.CN.md) · [← 统计显著性](06-Statistical-Significance.CN.md) · [A/B 测试与配对评估 →](08-AB-Testing-and-Paired-Evaluation.CN.md)

## 问题与先修

置信区间（confidence interval）来自在给定假设下具有指定长期覆盖率的程序。二项 Wald 区间在零失败时退化。反演得分检验不等式可得边界表现更合理的 Wilson 区间。

先修阅读 · [统计显著性](06-Statistical-Significance.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：在 z=1.96 下至少多少次全部成功，Wilson 下界才能大于 .95？

## 推导与手算实例

得分检验将观测比例与候选总体比例比较，并采用候选值计算方差。保留在所选阈值下与观测相容的全部候选值。在全成功情形，除端点外可将不等式除以一减候选值；端点一也满足不等式。

十次独立试验全部成功，代入观测比例一。解不等式得到下界 10/(10+1.96²)≈.7225，上界一。十次成功仍有明显不确定性。

```math
(\hat p-p)^2\le z^2p(1-p)/n
```

```math
1-p\le z^2p/n\quad\Longrightarrow\quad p\ge n/(n+z^2)=10/13.8416
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def wilson_all_success_lower(n,z=1.96):
    return n/(n+z*z)

print(wilson_all_success_lower(10))
```

## 对照实验与工程含义

将样本数增至 100，观测分数仍为满分。大样本提供更多关于罕见失败的信息，因此下界升高。

```python
print(wilson_all_success_lower(100))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_wilson_all_success_lower_baseline test_examples.WorkedExamples.test_wilson_all_success_lower_intervention
```

## 英文面试与独立检查

**独立练习。** 在 z=1.96 下至少多少次全部成功，Wilson 下界才能大于 .95？

How do repeated prompts from the same user affect coverage?

同一用户反复提交提示会如何影响覆盖率？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-07)

[一手资料](https://itl.nist.gov/div898/handbook/prc/section2/prc241.htm)
