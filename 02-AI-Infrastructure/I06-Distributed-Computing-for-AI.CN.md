# I06 · AI 分布式计算

[English](I06-Distributed-Computing-for-AI.md) · [简体中文](I06-Distributed-Computing-for-AI.CN.md) · [目录](README.CN.md) · [← I05](I05-LLM-Inference-Engine.CN.md) · [I07 →](I07-Distributed-Training-Infrastructure.CN.md)

## 概览与学习目标

以通信前后各张量的归属选择集合通信（collective）。通过实际双进程 Gloo 结果区分 rank 语义与环形流量模型。rank 标识组成员，world size 是组成员数量。

先修阅读 · [10-Networking-TCP-and-RPC](../00-Foundations/03-Computer-Systems/10-Networking-TCP-and-RPC.CN.md) · [11-Distributed-Systems-Fundamentals](../00-Foundations/03-Computer-Systems/11-Distributed-Systems-Fundamentals.CN.md)

## 原理与数据流

AllReduce 对对应元素归约并将结果返回所有 rank。AllGather 在各 rank 拼接各自分片。ReduceScatter 先归约再在每个 rank 留一个分片。All-to-All 向每个对端发送不同分区，例如专家分发。向量 [1,2] 与 [3,4] 的求和 AllReduce 使两端都得 [4,6]；双路 ReduceScatter 分别留下 [4] 和 [6]。数据类型、形状、组和调用顺序均为协议的一部分。

## 推导与手算

```math
V_{sent}=2(p-1)S/p,\qquad T_{ring}\approx2(p-1)\alpha+V_{sent}/B
```

将 S 字节均分成 p 块。环形 reduce-scatter 需 p−1 步，每步每 rank 发 S/p 字节；all-gather 重复该流量模式，因而有系数二。四个 rank 和 64 MiB 时，每 rank 发 96 MiB，也接收同量。这是单 rank 发送量，不是所有链路总量。小张量可能适合低延迟树。CPU 实验验证集合语义，不推断 Gloo 内部算法。

## 代码实践

用一、二、四个概念 rank 运行 parallel_models.py。reduce-scatter 每步发送不同块到下一 rank，接收端累加对应块。每步先复制要发送的块，避免模拟中出现同一步内意外传播。all-gather 后将每个 rank 与数组直接求和对比。distributed_lab.py 另用两个真实进程执行集合通信。

[Ring simulation](parallel_models.py) · [Gloo](distributed_lab.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python distributed_lab.py
```

## 工程权衡与排错

NCCL 按可用拓扑调度集合。RDMA 允许访问已注册的远端内存，省去逐消息目标 CPU 复制；InfiniBand 是可提供 RDMA 的网络。注册、传输、网卡与 GPU 的邻近性以及跨节点带宽都会影响开销。重叠执行在梯度桶就绪后启动通信，同时做独立计算。即使时间区间重叠，依赖和争用仍可能使通信进入关键路径。

## 通信重叠何时有效

若一个梯度桶通信需六毫秒，而后方只有四毫秒独立计算，即使无争用也至少暴露两毫秒尾部。大桶摊薄启动成本，但更晚就绪；小桶更早发起，但启动次数更多。rank 放置应优先让高流量组使用快速链路。检验重叠时，与其余条件相同的串行调度比较墙钟时间，并检查共享内存带宽是否使两个操作自身变慢。

```math
T_{exposed}\ge\max(0,T_{comm}-T_{independent})=\max(0,6-4)=2\;\mathrm{ms}
```

## 独立练习与英文面试

八个 rank、128 MiB 缓冲区时，环形发送量是多少？拓扑如何进入估算？

Two ranks hang intermittently after a conditional branch. What would you record before changing transport settings?

两个 rank 在条件分支后偶发挂起，更改传输设置前应记录什么？

[独立参考答案](Interview-Answers.CN.md#i06) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) · [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html)
