# 10 · 延迟、吞吐与成本

[English](10-Latency-Throughput-and-Cost.md) · [简体中文](10-Latency-Throughput-and-Cost.CN.md) · [目录](README.CN.md) · [← 基准测试设计](09-Benchmark-Design.CN.md) · [错误分析与回归测试 →](11-Error-Analysis-and-Regression-Testing.CN.md)

## 问题与先修

延迟（latency）属于请求，吞吐量（throughput）属于时间窗口。有效吞吐量（goodput）只计满足服务目标的结果。每成功成本会把包括失败在内的总成本分摊给成功任务。

先修阅读 · [基准测试设计](09-Benchmark-Design.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：零成功但有开支时每成功成本如何报告？

## 推导与手算实例

定义共同观测窗口，并决定按到达还是完成计数。跨越窗口边界的积压会使到达率与完成率分离。总成本应一次除以成功任务数；逐尝试平均比值会遗漏没有成功分母的失败。零成功须明确报告约定。

20 秒内完成 100 次尝试，其中 80 次有效且及时。原始吞吐每秒 5，有效吞吐每秒 4。若成功数为这 80 次，总成本 12 单位，每成功成本 .15。

```math
G=N_{valid,ontime}/T,\qquad C_s=C_{total}/N_{success}
```

```math
Q=100/20=5,\quad G=80/20=4,\quad C_s=12/80=0.15
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def service_metrics(total,qualified,seconds,cost):
    return total/seconds,qualified/seconds,cost/qualified

print(service_metrics(100,80,20,12))
```

## 对照实验与工程含义

收紧期限，只剩 60 次达标。原始吞吐仍为五，有效吞吐下降，每达标成本增加。报告中应给出期限定义。

```python
print(service_metrics(100,60,20,12))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_service_metrics_baseline test_examples.WorkedExamples.test_service_metrics_intervention
```

## 英文面试与独立检查

**独立练习。** 零成功但有开支时每成功成本如何报告？

Why might batching improve throughput while hurting goodput?

批处理为何可能提升吞吐却降低有效吞吐？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-10)

[一手资料](https://arxiv.org/abs/1911.02549)
