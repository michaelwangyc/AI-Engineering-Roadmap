# 02 · CPU 与指令执行

[English](02-CPU-and-Instruction-Execution.md) · [简体中文](02-CPU-and-Instruction-Execution.CN.md) · [目录](README.CN.md) · [← 计算机体系结构](01-Computer-Architecture.CN.md) · [存储层次 →](03-Memory-Hierarchy.CN.md)

## 问题与先修

流水线（pipeline）让不同指令的不同阶段重叠。单项延迟为经过各阶段的时间；填满后吞吐量受最慢阶段限制。依赖和停顿会减少重叠。

先修阅读 · [计算机体系结构](01-Computer-Architecture.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：流水线填满后加入一次两周期停顿，八项共需多少周期？

## 推导与手算实例

首个结果需经过全部 k 阶段。理想单发射且无停顿时，其余结果每隔一周期完成，故有加法形式的填充项。分支误预测会丢弃部分已执行工作。须区分依赖前一结果与独立操作争用同一资源。

四个均衡的单周期阶段中，单项需四周期。八个独立项目需十一周期，不重叠则需 32 周期。真实数据依赖可能阻止逐周期发射。

```math
C=k+(n-1)
```

```math
C_{serial}=8(4)=32,\qquad C_{pipe}=4+7=11
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def pipeline_cycles(items,stages):
    return stages+items-1 if items else 0

print(pipeline_cycles(8,4))
```

## 对照实验与工程含义

将批量设为一，此时填充延迟占主导，没有重叠收益。画出每项平均周期对批量的曲线可观察渐近值。

```python
print(pipeline_cycles(1,4))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_pipeline_cycles_baseline test_examples.WorkedExamples.test_pipeline_cycles_intervention
```

## 英文面试与独立检查

**独立练习。** 流水线填满后加入一次两周期停顿，八项共需多少周期？

How could two instructions retire per cycle?

为何每周期可退休两条指令？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-02)

[一手资料](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
