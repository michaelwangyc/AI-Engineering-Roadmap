# 16 · 系统实验与面试

[English](16-Systems-Experiment-and-Interview.md) · [简体中文](16-Systems-Experiment-and-Interview.CN.md) · [目录](README.CN.md) · [← 算术强度与 Roofline](15-Arithmetic-Intensity-and-Roofline.CN.md)

## 问题与先修

将串行延迟预算与组件耗时结合。先用受控模型预测必须改变的部分，再设计可证伪该预测的工作负载。需区分解析上界和实测硬件吞吐量。

先修阅读 · [算术强度与 Roofline](15-Arithmetic-Intensity-and-Roofline.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：设计区分带宽限制与串行开销过大的实验。

## 推导与手算实例

用各资源自身容量把工作量换成秒。完美重叠可隐藏较短的服务需求，却不能隐藏较长者。仅加上确定与两者串行的开销。若观测延迟超过下界，原因可能是利用率低或额外工作，仅凭差距不能判断。

某阶段需 20 亿 FLOP、移动 100 MB，另有 3 ms 串行开销。在 100 GFLOP/s 与 10 GB/s 下，两个资源下界为 20 和 10 ms。含开销的理想耗时至少 23 ms。

```math
T\ge\max(F/P,B/W)+T_{serial}
```

```math
T\ge\max(2\times10^9/10^{11},10^8/10^{10})+0.003=0.023\;\mathrm{s}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def stage_bound(flops,bytes_moved,peak,bw,overhead):
    return max(flops/peak,bytes_moved/bw)+overhead

print(stage_bound(2e9,1e8,1e11,1e10,.003))
```

## 对照实验与工程含义

峰值算力翻倍。计算与带宽下界均为十毫秒。预测字节数和带宽固定、算力再次翻倍时的结果。

```python
print(stage_bound(2e9,1e8,2e11,1e10,.003))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_stage_bound_baseline test_examples.WorkedExamples.test_stage_bound_intervention
```

## 英文面试与独立检查

**独立练习。** 设计区分带宽限制与串行开销过大的实验。

How would you disprove the model with a trace?

怎样用追踪反驳该模型？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-16)

[一手资料](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf)

## 综合实践

[profile_cpu.py](profile_cpu.py) · [Results / 实测结果](Results.md)

```bash
python3 profile_cpu.py
```
