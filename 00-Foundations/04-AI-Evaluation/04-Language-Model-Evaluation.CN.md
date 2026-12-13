# 04 · 语言模型评估

[English](04-Language-Model-Evaluation.md) · [简体中文](04-Language-Model-Evaluation.CN.md) · [目录](README.CN.md) · [← 分类与回归指标](03-Classification-and-Regression-Metrics.CN.md) · [任务成功指标 →](05-Task-Success-Metrics.CN.md)

## 问题与先修

token 级评估计算模型给真实续写的概率。按实际计分 token 数汇总负对数概率。对每篇困惑度等权平均得到不同量，会掩盖长度差异。

先修阅读 · [分类与回归指标](03-Classification-and-Regression-Metrics.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：若错误计入一个概率为一的填充 token，困惑度如何偏移？

## 推导与手算实例

把各 token 条件概率相乘得到序列分数。取负对数把乘积变为可加总量。再除以实际评分 token 数得到平均惊奇度，取指数可解释为有效分支数。计数前应一致遮蔽填充和仅作提示的标签。

一篇文档有一个概率 .5 的目标，另一篇有三个概率 .25 的目标。负对数似然总和为 7 ln 2。除以四个目标再取指数得 2^(7/4)，约 3.364。

```math
\mathrm{PPL}=\exp\left(\frac{\sum_d NLL_d}{\sum_d T_d}\right)
```

```math
-\log(0.5\times0.25^3)=7\log2,\qquad \exp(7\log2/4)=2^{7/4}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python
import math
import statistics

def pooled_ppl(probabilities):
    return math.exp(statistics.mean(-math.log(p) for p in probabilities))

print(pooled_ppl([.5,.25,.25,.25]))
```

## 对照实验与工程含义

固定每 token 概率，无论文档边界如何，几何平均的倒数均为四。若被评分的条件概率固定，切分文档不能改变分数。

```python
print(pooled_ppl([.25,.25,.25]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_pooled_ppl_baseline test_examples.WorkedExamples.test_pooled_ppl_intervention
```

## 英文面试与独立检查

**独立练习。** 若错误计入一个概率为一的填充 token，困惑度如何偏移？

Why is perplexity across tokenizers hard to compare?

跨分词器的困惑度为何难以比较？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-04)

[一手资料](https://huggingface.co/docs/transformers/perplexity)
