# I08 · 分布式推理基础设施

[English](I08-Distributed-Inference-Infrastructure.md) · [简体中文](I08-Distributed-Inference-Infrastructure.CN.md) · [目录](README.CN.md) · [← I07](I07-Distributed-Training-Infrastructure.CN.md) · [I09 →](I09-AI-Infrastructure-Performance-Engineering.CN.md)

## 概览与学习目标

追踪预填充与解码分属不同工作单元的请求。判断必须跨边界传输的状态，以及传输何时会抵消独立调度收益。两端使用同一权重，在评价延迟前先核对 logits。

先修阅读 · [12-Inference-KV-Cache](../00-Foundations/01-LLM-Fundamentals/12-Inference-KV-Cache.CN.md)

## 原理与数据流

列并行线性层切输出维后拼接局部结果；行并行切输入维并对局部输出求和。流水线在层分段间传送隐藏激活。分离式服务按执行阶段拆分：预填充可能向解码端传输全部层的前缀 KV。有效迁移需要形状、模型身份、精度、布局、token 位置和归属一致。仅迁移张量而偏移错误会静默改变旋转相位。

## 推导与手算

```math
B_{transfer}=2LTH_{kv}d_hs,\qquad t_{min}=B_{transfer}/BW
```

若 L=32、T=4096、八个 KV 头、头宽 128、每元素两字节，每个请求有 512 MiB KV。在假设持续带宽 25 GiB/s 时，仅传输下界即为 20 ms。估算真实交接还要计入排队、打包、复制与争用。Gloo 实验采用小型 F01 解码器：rank 0 发送三 token 前缀的所有键值张量，rank 1 解码下一 token，再与未分割四 token 前向核对 logits。

## 代码实践

追踪 distributed_lab.py 中的激活收发与独立 KV 迁移。目标端依据已知模型契约分配各层形状。生产服务需要带版本的控制消息，并校验形状和精度。固定双 rank 协议在回环上验证张量等价；远端接纳、弹性工作池与容错 RPC 服务尚需单独工程实现。

[KV handoff](distributed_lab.py) · [Tensor parallel projection](labs.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python distributed_lab.py
```

## 工程权衡与排错

按剩余内存、预计输入输出长度与拓扑路由。KV 卸载以链路流量和未来恢复延迟换设备容量。前缀亲和只有在目标健康且版本匹配时才节省重算。可重试交接应保留源副本到目标确认，标识请求代次并对重试去重。中断传输不得让解码端看到未完成 KV。

## 为交接协议设置版本

接收端须区分有效完整代次与未传完代次。先临时分配目标页，验证层与形状元数据，复制全部块并确认完成，最后原子发布供解码使用的页表。重试使用请求 ID 和代次计数。若目标在确认前消失，按明确策略保留或重算源前缀。本实验模型为两层、三位置、两个 KV 头、头宽八及 FP32，传输有效载荷为 768 字节，不含会合协议与张量元数据。

```math
2\times2\times3\times2\times8\times4=768\;\mathrm{bytes}
```

## 独立练习与英文面试

按线性投影的输入宽度划分时，为何不能拼接结果？

If a remote queue saves 12 ms but moving KV takes at least 20 ms, when might disaggregation still be justified?

若远端队列节省 12 ms，但 KV 迁移至少 20 ms，何时分离式服务仍可能合理？

[独立参考答案](Interview-Answers.CN.md#i08) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://arxiv.org/abs/2401.09670) · [Splitwise](https://arxiv.org/abs/2311.18677)
