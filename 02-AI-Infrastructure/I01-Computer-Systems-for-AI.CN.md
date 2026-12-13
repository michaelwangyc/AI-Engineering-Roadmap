# I01 · 面向 AI 的计算机系统

[English](I01-Computer-Systems-for-AI.md) · [简体中文](I01-Computer-Systems-for-AI.CN.md) · [目录](README.CN.md) · [I02 →](I02-GPU-Architecture-and-Accelerated-Computing.CN.md)

## 概览与学习目标

从 F03 的实测遍历与 Roofline 模型出发。给定一个 Transformer 投影，先针对指定的存储边界推导算术强度（arithmetic intensity），预测瓶颈，再设计可推翻预测的测量。先修知识包括矩阵形状以及字节与元素的区别。

先修阅读 · [15-Arithmetic-Intensity-and-Roofline](../00-Foundations/03-Computer-Systems/15-Arithmetic-Intensity-and-Roofline.CN.md) · [13-Performance-Measurement-and-Profiling](../00-Foundations/03-Computer-Systems/13-Performance-Measurement-and-Profiling.CN.md)

## 原理与数据流

对于 X[M,K]W[K,N]，每个输出元素累积 K 个乘积。把融合乘加计为两个 FLOP，总运算量约 2MKN。若权重为冷数据且输出独立存储，各输入只读一次、输出只写一次给出乐观流量下界。缓存驱逐、布局转换与中间张量都会增加真实传输量。若权重已驻留，必须重新定义边界。

## 推导与手算

```math
I=\frac{2MKN}{s(MK+KN+MN)},\qquad P\le\min(P_{peak},I\,BW)
```

当 M=1、K=N=1024，FP16 的 s=2 字节。运算量 2,097,152 FLOP，最少流量 2,101,248 字节，略低于每字节一 FLOP。M 增至 64 后复用同一权重，134,217,728 FLOP 对应 2,359,296 字节，约 56.9 FLOP/字节。假设拐点为五，此变化会改变哪个上界更低。这两个数都是推导值。

## 代码实践

F03 的 profile_cpu.py 使用同一 FP64 数组比较两种遍历。转置改变步幅但不复制，逐逻辑行求和会改变内层访问模式。先核对总和，再比较中位数。本章复用 F03 的 roofline 函数；解释离上界的差距前，带宽应来自同一存储边界的测量。

[F03 CPU traversal](../00-Foundations/03-Computer-Systems/profile_cpu.py) · [Roofline](labs.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python labs.py
```

## 工程权衡与排错

预填充（prefill）的 token 维较长，允许权重复用。单请求解码（decode）常为一个新 token 读取大量权重。批处理可能提高设备利用率，同时增加排队。可回放相同提示并固定输出长度以隔离这些因素，记录冷热状态，将主机调度与设备执行分开。F03 的行列遍历展示了相同运算量也会产生不同耗时。

## 测量负载转折点

对 K=N=d 的 FP16 投影，强度为 Md/(2M+d)。M 增大后权重读取被摊薄，输入输出项逐渐主导。解出跨越拐点 R 的批量可得 M ≥ Rd/(d−2R)，前提 d>2R。d=1024、R=5 时首个满足条件的整数为六。推导假定三个矩阵各跨边界一次；实际解码还需扫描随上下文增长的 KV，因此仅投影跨越拐点未必代表端到端转折。

```math
M_{cross}=\left\lceil\frac{Rd}{d-2R}\right\rceil=\left\lceil\frac{5120}{1014}\right\rceil=6
```

## 独立练习与英文面试

某批次传输 400 MB、执行 1.2 GFLOP，设备带宽 50 GB/s、峰值 1 TFLOP/s。计算两个时间下界并提出一项干预。

Hold K and N fixed and increase M. Which counter would distinguish reuse from merely better parallel occupancy? Why can measured performance appear above your roof?

固定 K、N 并增大 M，哪种计数器能区分数据复用与单纯提高并行占用？为何性能看似可能超过所画上界？

[独立参考答案](Interview-Answers.CN.md#i01) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf)
