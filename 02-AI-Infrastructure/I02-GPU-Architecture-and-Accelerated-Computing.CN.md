# I02 · GPU 架构与加速计算

[English](I02-GPU-Architecture-and-Accelerated-Computing.md) · [简体中文](I02-GPU-Architecture-and-Accelerated-Computing.CN.md) · [目录](README.CN.md) · [← I01](I01-Computer-Systems-for-AI.CN.md) · [I03 →](I03-CUDA-and-GPU-Programming.CN.md)

## 概览与学习目标

将矩阵块映射到线程、线程束（warp）和流式多处理器（SM）。预测对齐 warp 的内存事务，区分隐藏延迟与减少流量。沿用 I01 对存储边界的字节计数。

先修阅读 · [04-Cache-and-Memory-Access](../00-Foundations/03-Computer-Systems/04-Cache-and-Memory-Access.CN.md) · [14-Parallel-Computing-Fundamentals](../00-Foundations/03-Computer-Systems/14-Parallel-Computing-Fundamentals.CN.md)

## 原理与数据流

SM 在部分 warp 等待时发射其他就绪 warp。单指令多线程（SIMT）以通道掩码执行共同指令。分支分歧可能拆成多个带掩码路径；若谓词在整个 warp 一致，则不一定分裂。寄存器为私有状态，共享内存属于线程块，HBM 是设备内存。Tensor Core 在形状、布局及精度符合要求时执行矩阵指令；仅更改数据类型不能证明它实际被使用。

## 推导与手算

```math
N_{sector}=\left|\left\{\lfloor a_i/32\rfloor:0\le i<32\right\}\right|
```

32 个活跃通道各读四个对齐字节，地址 0、4、…、124 占四个 32 字节扇区。步幅改为 128 字节时，每个通道触及不同扇区，同样 128 有效字节需 32 个扇区。这个模型针对一条 warp 指令；缓存之后的物理 HBM 事务数另需测量。若基址偏移四字节，连续情形会跨五个扇区。

## 代码实践

从 sectors(stride) 追到 F03 的 touched_lines。它计算字节地址除以扇区大小所得的不同商。本例假设基址对齐、全 warp 活跃且加载四字节。可改成半数通道活跃或基址偏移。应区分事务效率与占用率：访问高效的 warp 在缺少其他就绪 warp 时仍会等待。

[Warp sector experiment](labs.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python labs.py
```

## 工程权衡与排错

驻留线程块同时受寄存器、共享内存、warp 数与块槽位限制。占用率（occupancy）为活跃 warp 数除架构上限。提高占用率可能隐藏延迟，但强制限制寄存器可能导致溢出到内存。多 GPU 应区分 PCIe、点对点 NVLink 与 NVSwitch 交换网络，在给设备对指定带宽前核对拓扑和真实的对等访问能力。

## 占用率的资源预算

假设一个示例 SM 支持 64 个驻留 warp、65,536 个 32 位寄存器、64 KiB 共享内存及至少八个块。256 线程块含八个 warp，每线程 32 个寄存器，共用 8192 个寄存器。若每块还需 20 KiB 共享内存，驻留块数取 warp 限制八、寄存器限制八、共享内存限制三的最小值。由此理论占用率为 24/64 = 37.5%。实际 GPU 需核对资源分配粒度和架构上限。在假设提速前先推导共享内存减半后的情况。

```math
B_{res}=\min(\lfloor64/8\rfloor,\lfloor65536/8192\rfloor,\lfloor64/20\rfloor)=3
```

## 独立练习与英文面试

若激活偶有大值，如何比较 FP16 与 BF16？哪些测量能支持降低精度？

If an SM has 64 KiB available shared memory, how many blocks using 20 KiB each can reside by this constraint? Is that enough to predict throughput?

若 SM 可用共享内存为 64 KiB，每块用 20 KiB，该约束允许几块驻留？是否足以预测吞吐？

[独立参考答案](Interview-Answers.CN.md#i02) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) · [CUDA programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/)
