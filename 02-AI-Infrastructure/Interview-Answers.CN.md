# Infra 面试参考答案

[English](Interview-Answers.md) · [简体中文](Interview-Answers.CN.md)

## I01

[面向 AI 的计算机系统](I01-Computer-Systems-for-AI.CN.md)

访存下界 8 ms，算术下界 1.2 ms。可通过复用或融合减少字节，再检查耗时与传输量。若流量无法减少，仅增加运算单元无法突破 8 ms。

在与带宽相同的边界测量传输字节，按输出 token 归一化。每 token 字节下降支持复用解释。超过上界时检查 FLOP 计数约定、驻留操作数、带宽边界以及峰值估计。

**English rehearsal**

Measure transferred bytes at the same boundary as bandwidth and normalize by output tokens. Fewer bytes per token supports reuse. A point above the roof suggests inconsistent FLOP conventions, cached operands, a different bandwidth boundary or underestimated peak.

## I02

[GPU 架构与加速计算](I02-GPU-Architecture-and-Accelerated-Computing.CN.md)

BF16 相比 FP16 有更宽指数范围与更少尾数位。按实际累积精度检查溢出、逐层误差与任务表现，并在目标形状和 GPU 上测量真实吞吐。

整除得三个块，其他约束可能更紧。寄存器或 warp 槽位可先达到上限。需在目标 GPU 上测量实际占用率、内存停顿和吞吐；扇区实验仅验证地址分组。

**English rehearsal**

Integer division gives three blocks before other limits. Registers or warp slots can bind first. Measure achieved occupancy, memory stalls and throughput on the target GPU; the sector experiment checks address grouping only.

## I03

[CUDA 与 GPU 编程](I03-CUDA-and-GPU-Programming.CN.md)

2×16²×4=2048 字节。此映射中 T 翻倍会使共享存储及每块线程数变为四倍。驻留能力、尾部掩码和最大块尺寸都可能限制收益。

两个输入块中越过 K 的索引都应贡献零。小矩阵可能导致大部分通道闲置，仍需每块两次屏障。只有在相同形状、精度和计时边界下比较两种内核，才可给出加速结论。

**English rehearsal**

Any index beyond K in either input tile contributes zero. Small shapes can leave most lanes idle and pay two barriers per tile. Compare both kernels at fixed shapes and dtype with matching timing boundaries before claiming acceleration.

## I04

[PyTorch 内部机制与 AI 编译器](I04-PyTorch-Internals-and-AI-Compiler.CN.md)

逻辑总量为 8,000,000 字节。中间量原本在缓存中或融合引起寄存器溢出时，物理流量可能不同。

按 1025 个有效通道求平均。若用 2048 作分母，零填充会改变缩放。分别测量首次编译、守卫失配、连续化复制、稳态设备耗时和同步。

**English rehearsal**

Divide by 1025 valid channels. Averaging zero-filled lanes over 2048 changes scale. Separate first compilation, guard misses, materialized contiguous copies, steady device time and synchronization.

## I05

[大语言模型推理引擎](I05-LLM-Inference-Engine.CN.md)

在非空前缀后追加块，对比逐位置 logits 与整前缀结果。预留后注入错误，检查空闲页 ID 唯一性，再用无关提示与干净引擎对照。

释放该请求所有页，包括未用预留页。还需检查取消、公平性、压力、泄漏、排队和随机分布。实验注入模型失败并在复用前核对空闲页清单。

**English rehearsal**

Release all pages owned by that request, including unused reservations. Check cancellation, fairness, pressure, leaks, queue time and stochastic distribution separately. The lab injects a model failure and verifies the free-page inventory before reuse.

## I06

[AI 分布式计算](I06-Distributed-Computing-for-AI.CN.md)

每 rank 跨十四个逻辑步骤发 224 MiB。慢链路、共享网卡或路由争用可能改变有效带宽或令分层集合更合适。

在集合调用前后记录 rank、进程组、序号、操作、形状和精度。若一端 AllReduce 而另一端进入屏障，改变带宽不能对齐协议。设置有界超时，定位第一个分歧调用。

**English rehearsal**

Log rank, group, sequence number, operation, shape and dtype around each collective. If rank zero calls an all-reduce while rank one enters a barrier, changing bandwidth cannot align the protocol. Add bounded timeouts and inspect the first divergent call.

## I07

[分布式训练基础设施](I07-Distributed-Training-Infrastructure.CN.md)

所列张量共十进制 12 GB。若另存 FP32 主权重再加 4 GB，并另计激活、临时缓冲区与分配器开销。对每种分片方案注明分片对象。

动量、调度器、精度缩放、随机状态和数据游标都会影响下一步。应保存相互一致的状态，仅在各分片持久化后发布完成清单。本地实验恢复权重与动量；跨节点保存时进程退出及弹性重启属于后续硬件验证。

**English rehearsal**

Momentum, scheduler, scaling, RNG and data cursor can affect the next update. Persist mutually consistent state and publish a completion manifest only after every shard is durable. The local experiment restores weights and momentum; process death during multi-node save and elastic restart are hardware-stage tests.

## I08

[分布式推理基础设施](I08-Distributed-Inference-Infrastructure.CN.md)

每个分片为相同输出坐标贡献部分和，应相加，偏置仅加一次。列分片的输出坐标互不相交，因此可拼接。

该请求串行交接至少多八毫秒。对整体负载，独立资源池可能改善有效吞吐或容量，应测量排队分布、可重叠时间和失败迁移。若仅优化本请求延迟，给定数字支持本地解码。

**English rehearsal**

For this request the serial handoff loses at least eight milliseconds. At workload level separate pools may improve goodput or capacity; measure queue distributions and overlap and include failed transfers. For a latency-only decision on this request the given figures favor local decode.

## I09

[AI 基础设施性能工程](I09-AI-Infrastructure-Performance-Engineering.CN.md)

不能。需采集各次发射时间、成功请求、完成期限与实际成本；单一 token 汇总计数丢失这些信息。

记录到达、接纳、预填充开始结束及首发时间。按输入长度和负载比较分布。若到达至接纳变长而预填充稳定，指向批处理或队列压力。用策略不变的配对对照验证。

**English rehearsal**

Record arrival, admission, prefill start/end and first emission. Compare distributions conditional on input length and load. Longer arrival-to-admission with stable prefill suggests batching or queue pressure. Benchmark an unchanged policy as a paired control.

## I10

[综合项目与技术答辩](I10-Capstone-and-Interview-Mastery.CN.md)

缺少块屏障可能仅在 GPU 上破坏最后一个非完整块。编译 CUDA 程序，将非整除形状与稠密基线对照，使用支持的同步检查器，再用较大网格重复。对网络结论则要将本地 Gloo 证据与真实跨节点传输追踪对照。

分别验证两个变更再联测。覆盖不规则形状、步幅、精度、极端 logits、缓存边界、EOS 和故障恢复。核对数值容差与生成结果，在相同负载下测量含尾部的指标，并保留各自独立回退开关。CPU 证据不能证明 GPU 提速或多节点可靠性。

**English rehearsal**

Test each change independently and then together. Exercise irregular shapes, strides, dtypes, extreme logits, cache boundaries, EOS and failure recovery. Check numerical tolerance and generated output, benchmark matched loads including tails and keep an independently reversible switch for each change. CPU evidence cannot establish a GPU speedup or multi-node reliability.

## Defense

1. 按指令计扇区，缓存可吸收部分流量，HBM 需设备计数器核验。
2. 两阶段、每阶段三步、每步 16 MiB，每 rank 发 96 MiB。启动、拓扑与争用仍决定时间。
3. 对位置 3 与 4，逻辑页和槽分别为 (0,3)、(1,0)。用同一权重检查分块追加与整前缀 logits；不要仅比较 argmax。
4. 页大小一无末页空位，但表长。页大小十六最多浪费十五槽；实测各请求所留空位与索引开销。
5. 核对相同下一批、模型参数、优化器矩、学习率、随机状态与归约分母，再定位第一个分歧梯度。
6. 加总源排队、预填充、打包、传输、目标排队与解码；仅对真正并行部分扣除重叠。
7. 缓存键含模型版本、适配器、token、位置与隔离域。只读页计引用，部分页分叉前复制；取消只递减自身引用，到零才回收。
