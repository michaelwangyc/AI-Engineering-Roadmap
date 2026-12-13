# I07 · 分布式训练基础设施

[English](I07-Distributed-Training-Infrastructure.md) · [简体中文](I07-Distributed-Training-Infrastructure.CN.md) · [目录](README.CN.md) · [← I06](I06-Distributed-Computing-for-AI.CN.md) · [I08 →](I08-Distributed-Inference-Infrastructure.CN.md)

## 概览与学习目标

先使用全局批量复现一次优化器更新，再把同一批量分到两个 CPU rank。检查模型参数，并在恢复优化器状态后检查第二次更新。以这个不变量分析更大规模并行策略。

先修阅读 · [11-Training-Alignment](../00-Foundations/01-LLM-Fundamentals/11-Training-Alignment.CN.md)

## 原理与数据流

数据并行（DDP）复制参数、计算本地样本并同步梯度。各地批量等大时，本地均值梯度的平均等于全局均值。若掩码导致有效 token 数不同，直接平均本地均值会改变目标。应累加局部损失和再按全局计分数归一化，同时考虑框架自带的梯度平均。分桶能将反向计算与通信重叠。

## 推导与手算

```math
g=\frac{\sum_r n_r g_r}{\sum_r n_r}
```

若各 rank 分别计分一和三个 token，均值梯度为 2 和 6，正确全局梯度是 (2+18)/4=5，按 rank 等权平均仅为 4。实验每端两个样本，用整批参考核对两次带动量 SGD 更新，首步原子发布检查点、清空状态、加载并核对下一步。该测试检验同一主机与规模的恢复；弹性重分片还需要记录归属和进度的元数据。

## 代码实践

查看 distributed_lab.py 中的数据切片及 DDP 反向。参考模型初始参数相同，但观察整批数据。第二步更新之前须重新加载保存的动量。另可改变 stage_times 中微批数；平衡的仅前向流水线有 p 个耗时 t 的阶段和 m 个微批时，总时间为 (p+m−1)t。反向调度、通信和激活驻留需另建模型。

[DDP and checkpoint](distributed_lab.py) · [Pipeline schedule](parallel_models.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python distributed_lab.py
```

## 工程权衡与排错

ZeRO 逐步分片优化器状态、梯度与参数。FSDP 可在计算前聚集参数分片并对梯度做 reduce-scatter，以带宽换驻留内存。张量并行划分层内矩阵维度。流水线并行按层分段，用微批减少气泡。序列和上下文并行划分与序列有关的激活或注意力计算；专家并行将 token 派给专家所在设备。激活检查点以重算换内存。混合精度须明确计算、累积及优化器数据类型。Megatron-LM 与 DeepSpeed 可组合这些方法；比较配置前检查各阶段内存、通信组及检查点格式。

## 选择首个并行维度

若模型可放入单 GPU 且有许多独立样本，数据并行是直接基线。若优化器状态主导，宜先估算状态分片，再决定是否切分所有层。若单层本身超容量，张量分片能降低层内驻留，但会增加对延迟敏感的集合通信。平衡的四阶段仅前向流水线配八个微批时，理想利用率为 8/11≈72.7%。更多微批可减少填充与排空气泡，但微批过小可能损害 GEMM 利用率。训练调度还需保存或重算激活，并执行反向计算。

```math
U_{forward}=\frac{m}{m+p-1}=\frac{8}{11}
```

## 独立练习与英文面试

十亿参数模型使用两字节参数、两字节梯度及两个 FP32 Adam 矩。估计分片前这些持久张量占用。

Why can a resumed model match the saved weights but diverge on its next training step? What is required beyond the lab for fault tolerance?

为何恢复后的权重相同，下一训练步却会分歧？实际容错还需什么？

[独立参考答案](Interview-Answers.CN.md#i07) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [ZeRO](https://arxiv.org/abs/1910.02054) · [Megatron-LM](https://arxiv.org/abs/1909.08053) · [DeepSpeed](https://github.com/microsoft/DeepSpeed)
