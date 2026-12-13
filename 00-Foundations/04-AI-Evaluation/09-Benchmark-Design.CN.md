# 09 · 基准测试设计

[English](09-Benchmark-Design.md) · [简体中文](09-Benchmark-Design.CN.md) · [目录](README.CN.md) · [← A/B 测试与配对评估](08-AB-Testing-and-Paired-Evaluation.CN.md) · [延迟、吞吐与成本 →](10-Latency-Throughput-and-Cost.CN.md)

## 问题与先修

基准（benchmark）需要负载分布、计分契约和资源预算。提示数量固定不代表工作量相同，因为长度可能不同。应按影响成本的条件分层并报告聚合权重。

先修阅读 · [A/B 测试与配对评估](08-AB-Testing-and-Paired-Evaluation.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：两个分层的 p95 平均是否等于总体 p95？

## 推导与手算实例

每层请求服务耗时总和等于该层数量乘均值。先汇总这些总耗时再除总数。分位数一般不能这样合并，应聚合原始观测或兼容直方图。计时基准还需定义冷启动、预热和并发度。

九个短请求各 10 ms，一个长请求 100 ms。逐请求平均为 19 ms，等权分层均值为 55 ms。比较实现前应冻结权重。

```math
\bar t=\sum_h n_h\bar t_h/\sum_h n_h
```

```math
\bar t=(9\times10+1\times100)/10=19\;\mathrm{ms}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def benchmark_mean(counts,means):
    return sum(n*m for n,m in zip(counts,means))/sum(counts)

print(benchmark_mean([9,1],[10,100]))
```

## 对照实验与工程含义

让各层样本数相等。即使实现未变，平均值也会变化。应区分组成效应与延迟退化。

```python
print(benchmark_mean([1,1],[10,100]))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_benchmark_mean_baseline test_examples.WorkedExamples.test_benchmark_mean_intervention
```

## 英文面试与独立检查

**独立练习。** 两个分层的 p95 平均是否等于总体 p95？

What makes a synthetic benchmark transferable?

什么使合成基准具有迁移价值？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-09)

[一手资料](https://arxiv.org/abs/1911.02549)
