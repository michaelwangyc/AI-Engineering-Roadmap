# I09 · AI 基础设施性能工程

[English](I09-AI-Infrastructure-Performance-Engineering.md) · [简体中文](I09-AI-Infrastructure-Performance-Engineering.CN.md) · [目录](README.CN.md) · [← I08](I08-Distributed-Inference-Infrastructure.CN.md) · [I10 →](I10-Capstone-and-Interview-Mastery.CN.md)

## 概览与学习目标

将优化主张转成可复现的负载对比。拆分预填充、解码、调度及传输成本，在调优前确定服务指标。复用 F04 的配对评估和 F03 的关键路径方法。

先修阅读 · [10-Latency-Throughput-and-Cost](../00-Foundations/04-AI-Evaluation/10-Latency-Throughput-and-Cost.CN.md)

## 原理与数据流

TTFT 是从到达到首 token，逐 token 延迟（ITL）为相邻发射间隔，TPOT 是单请求首 token 后的平均间隔。汇总所有间隔会给长输出更大权重。端到端延迟还含完成开销。吞吐为窗口内 token 数除墙钟时间；有效吞吐按满足质量和时限契约的完成请求计。硬件效率回答不同问题：MFU 用模型 FLOP/s 除对应理论峰值，要注明精度与是否计重算。带宽利用率也需要实测字节数及明确边界。

## 推导与手算

```math
TPOT=(t_N-t_1)/(N-1),\quad G=N_{qualified}/\Delta t,\quad C_s=C_{total}/N_{success}
```

请求从零开始，三个 token 于 8、11、16 ms 发射，TTFT 为 8，ITL 为 3、5，TPOT 为 4 ms。单 token 响应没有首 token 后间隔。若 20 秒发起 100 次尝试，总成本 12 单位且 80 次达标，有效吞吐为每秒 4 次，每达标请求成本 .15。容量规划还需输入负载、长度分布、并发和服务目标；用设备 token/s 除平均提示长度会混淆预填充与解码工作量。

## 代码实践

查看 Engine.generate 记录时间戳的位置。每轮回放共用到达起点，包含队列等待；首 token 时刻与相邻差值属于不同分布。外部基准测完整调用。固定种子与贪心解码控制负载，重复试验展示运行波动。生产容量规划应绘制有效吞吐、p95 随输入请求率变化的曲线，并在服务契约失效时停止加压。

[CPU replay](labs.py) · [Paired service experiment](performance.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python labs.py
```

## 工程权衡与排错

实验回放四个同时到达的 CPU 请求，固定输入与预算，预热两轮、测七轮。解释计时前所有输出 ID 必须匹配整前缀基线。分位数仅描述没有网络服务的小型封闭负载。部署回归测试需配对工作负载、交替执行顺序、重复测量，并考虑冷启动、开放环到达突发、超时和版本元数据。设备事件测内核区间，同步端到端计时还包括主机开销。

## 实测接纳并发度变化

在 Infra 目录运行 performance.py。固定模型权重与六个相同的四 token 提示，每请求生成六个 token，比较一个与三个接纳槽。九轮交替顺序，舍弃前两对。请求只有从批次到达起十毫秒内完成且生成序列匹配基线时才计入有效吞吐。期限为示例。报告保留主机、成功次数与墙钟分母；即使时间样本相同，改变期限也会改变指标。

```math
G_{pooled}=\frac{\sum_r N_{qualified,r}}{\sum_r T_r}
```

## 独立练习与英文面试

一个批次一秒为十个用户生成 100 token。能否从每秒 100 token 推断 p95 ITL 或每成功成本？

Kernel time improves 20% but p95 TTFT doubles. Which evidence would distinguish a batch policy regression from a compute regression?

内核耗时改善 20%，p95 TTFT 却翻倍。哪些证据能区分批处理策略退化与计算退化？

[独立参考答案](Interview-Answers.CN.md#i09) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://arxiv.org/abs/1911.02549) · [MLPerf Inference](https://github.com/mlcommons/inference)
