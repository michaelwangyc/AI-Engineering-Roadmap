# I04 · PyTorch 内部机制与 AI 编译器

[English](I04-PyTorch-Internals-and-AI-Compiler.md) · [简体中文](I04-PyTorch-Internals-and-AI-Compiler.CN.md) · [目录](README.CN.md) · [← I03](I03-CUDA-and-GPU-Programming.CN.md) · [I05 →](I05-LLM-Inference-Engine.CN.md)

## 概览与学习目标

从张量视图出发，追踪即时分派、自动微分、图捕获与降低过程。先预测存储偏移再查看计算图，区分证明图已捕获与证明融合机器内核已执行所需的证据。

先修阅读 · [07-Transformer-Block](../00-Foundations/01-LLM-Fundamentals/07-Transformer-Block.CN.md) · [11-Automatic-Differentiation](../00-Foundations/02-ML-DL-Fundamentals/11-Automatic-Differentiation.CN.md)

## 原理与数据流

张量包含底层存储、偏移、形状、数据类型及步幅。连续行主序 [3,5] 转置为 [5,3]，步幅 [1,5]，仍共享存储。假定行连续的内核会静默读错。分派器按 dispatch key 选择实现；自动微分记录反向所需的依赖和保存值。CUDA 缓存分配器保留释放块以复用，所以预留内存可超过活跃张量内存。诊断 OOM 时需区分活跃张量、预留块与碎片。

## 推导与手算

```math
offset(i,j)=offset_0+i\,s_0+j\,s_1
```

对转置后索引 [2,1]，元素偏移为 2×1+1×5=7。实验用 TorchDynamo 捕获 SiLU(x)×x，输出 FX 操作并在跨步输入上核对即时执行结果。自定义后端返回 graph.forward，因此此实验验证捕获。生产 Inductor 后端可能降低到 Triton 或其他目标。图断点、形状守卫与重新编译可主导短任务耗时。

## 代码实践

查看 compile_lab 的捕获回调。FX 节点描述操作与依赖，即时基线在非连续张量上检查输出。Triton 文件中一个程序处理一行，读取连续通道、归约并仅写有效位置。此实现要求行连续；支持任意步幅需要显式传入步幅或做经测量的复制。

[FX capture](labs.py) · [Triton row kernels](../06-Projects/GPU-Kernel-Lab/triton_rows.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python -m unittest -v test_infra.InfraTests.test_graph test_infra.InfraTests.test_reductions
```

另运行 [CPU Inductor 实验](compiler_cpu.py)。它在非连续 FP32 输入 [17,5] 和 [65,5] 上实际编译并执行 fullgraph 后端，与即时结果核对。

```bash
python compiler_cpu.py
```

## 工程权衡与排错

融合使中间量留在寄存器或共享内存中，减少全局流量。稳定 softmax 减去行最大值，再取指数并求和。RMSNorm 归约均方并乘学习权重。两个行内核均屏蔽非二次幂尾部；softmax 无效通道分数应为负无穷，而 RMS 无效项应贡献零。MLIR 以方言和降低步骤组织中间表示，XLA 使用 HLO 等表示。评估编译器时分别验证图级等价、生成代码及设备耗时。

## 安全融合归一化

对 RMSNorm，先以 FP32 累积平方，再计算倒平方根和缩放。x=[3,4]、单位权重且忽略 epsilon 时，均方为 12.5，归一化输出约 [.848528,1.131371]。每行一个程序的设计在行宽增大时可能提高寄存器压力或超出实际分块能力，此时多阶段归约需读写局部结果。在线 softmax 合并最大值 m₁、m₂ 时要把两份局部和缩放到较大最大值的坐标系，直接相加会得到错误分母。

```math
m=\max(m_1,m_2),\quad \ell=\ell_1e^{m_1-m}+\ell_2e^{m_2-m}
```

## 独立练习与英文面试

一个融合激活省去一百万个 FP32 中间元素的一次写入及随后读取，可节省多少流量？

For width 1025 and block width 2048, what denominator belongs in RMSNorm? What happens if graph capture succeeds but latency increases?

行宽 1025、块宽 2048 时 RMSNorm 分母是什么？捕获成功但延迟上升应如何排查？

[独立参考答案](Interview-Answers.CN.md#i04) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://docs.pytorch.org/docs/stable/torch.compiler.html) · [Triton fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) · [MLIR](https://mlir.llvm.org/docs/LangRef/) · [XLA](https://openxla.org/xla/architecture)
