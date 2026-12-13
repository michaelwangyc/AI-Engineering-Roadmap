# I10 · 综合项目与技术答辩

[English](I10-Capstone-and-Interview-Mastery.md) · [简体中文](I10-Capstone-and-Interview-Mastery.CN.md) · [目录](README.CN.md) · [← I09](I09-AI-Infrastructure-Performance-Engineering.CN.md)

## 概览与学习目标

在明确约束下答辩两个项目。先演示正确性，再计算内存与通信，最后描述本机性能。为 NVIDIA GPU 与多节点系统分别保留独立的验收路径。

先修阅读 · [13-Evaluation-Project-and-Interview](../00-Foundations/04-AI-Evaluation/13-Evaluation-Project-and-Interview.CN.md)

## 原理与数据流

MiniVLLM 组合分块预填充、连续接纳、固定 KV 池及批量贪心解码。追踪一页从预留、追加 token 到释放，包括注入异常。主要基线用相同权重重算整前缀。GPU Kernel Lab 组合 CPU 分块语义、稳定归约、朴素与分块 CUDA GEMM 及可选 Triton 行算子。基线为独立稠密乘积或框架归约。CPU 一致性验证数值目标，GPU 实现具备各自的可执行一致性检查。

## 推导与手算

```math
M_{pool}=2L\,N_{page}S\,H_{kv}d_hs
```

CPU 两层模型有 24 页，每页四槽、两个 KV 头、头宽八、FP32，池有效载荷为 24,576 字节。四请求长度与预算 (5,8)、(5,8)、(2,6)、(1,4) 至多各需 3、3、2、1 页，若同时驻留总计九页。实际基准最多同时接纳三个。有效载荷不含临时汇聚张量、权重及分配器开销。提出内存节省前计算页大小为一的情形：小页降低页内浪费，但增加表与汇聚开销。

## 代码实践

答辩时依次运行测试、受控引擎负载及双 rank 实验。调整性能选项前先定位一个输出不一致。在 GPU Kernel Lab 对照朴素与分块代码的非整除边界。在 NVIDIA 主机记录设备、驱动、工具链、编译选项、时钟、形状和事件计时；多节点还需记录拓扑与 rank 放置。

[MiniVLLM](../06-Projects/MiniVLLM/README.md) · [GPU Kernel Lab](../06-Projects/GPU-Kernel-Lab/README.md)

按目录说明配置环境后，在 Infra 目录运行

```bash
python -m unittest -v test_infra
```

## 工程权衡与排错

用 45 分钟答辩：十分钟推导 Roofline 与页数，十五分钟实现尾部掩码或缓存一致性测试，十分钟定位故意失败的请求，十分钟在时限预算内选择并行策略。合格演示应包含复现命令、可证伪预测、失败反例和注明边界的实测结果。作任何加速声明前，记录硬件矩阵与待验证项。

## 区分项目证据与预测

综合项目应记录负载、数学不变量、基线、实测量及欠缺的硬件检查。贪心 token 一致是必要条件，但相近 logits 即使有偏差仍可能保持 argmax，因此还需在恢复分页 K/V 后比较连续 logits。算子项目以非整除形状覆盖规则方阵容易漏掉的分支。对比失败时先缩小形状与批量，固定权重及输入，再定位第一个分歧层或块；将反例保留为回归测试后再判断修复是否成立。

```math
|a_i-b_i|\le\mathrm{atol}+\mathrm{rtol}\,|b_i|
```

## 独立练习与英文面试

举一个 CPU 测试不能排除的失败，并描述最小硬件复现。

Design a go/no-go review for replacing a dense reference with a fused GPU operator and switching service to paged KV in the same release.

设计一次上线评审，同时用融合 GPU 算子替代稠密基线，并把服务换为分页 KV。

[独立参考答案](Interview-Answers.CN.md#i10) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://arxiv.org/abs/2309.06180) · [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

## 综合答辩试题

1. **概念。** 解释 CPU 模拟中计数的 sector、GPU 缓存实际服务的事务与 HBM 字节之间的区别。
2. **推导。** 对四个 rank 的 64 MiB 梯度推导环形 AllReduce 发送量，再说明为什么该值本身不能预测耗时。
3. **实现。** 手写大小四的页表映射与两 token 跨页追加。构造位置偏移错误会导致 logits 不同的样例。
4. **权衡。** 在固定容量下比较页面大小一与十六。说明请求长度分布和末页浪费如何影响选择。
5. **排错。** 训练恢复后第一步偏离，但存盘权重相同。给出按依赖排序的验证步骤。
6. **架构。** 对长提示、短输出服务比较就地解码与远端解码，画出数据移动及队列边界。
7. **进阶追问。** 设计带失效隔离的跨请求前缀共享。解释部分填满页的写时复制及取消后的引用计数。

每项评分 0–2：0 为缺少机制或证据，1 为正确论证，2 为正确论证加独立推导、反例或可执行检查。先作答，再核对[答辩参考](Interview-Answers.CN.md#defense)。
