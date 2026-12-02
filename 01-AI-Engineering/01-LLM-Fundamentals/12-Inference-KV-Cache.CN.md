# 第 12 课 — 大语言模型推理与 KV 缓存（LLM Inference & KV Cache）

[English](12-Inference-KV-Cache.md) | [简体中文](12-Inference-KV-Cache.CN.md)

[目录](README.CN.md) · [← 11](11-Training-Alignment.CN.md) · [13 →](13-Implementation-Experiments.CN.md)

## 原理

预填充（prefill）处理提示并建立各层 K/V；每步解码投影新 token，再对缓存键和值做注意力。稠密注意力解码仍扫描历史。连续批处理（continuous batching）跨请求调度就绪 token；分页分配（paged allocation）减少碎片，并支持兼容上下文间共享。推测解码（speculative decoding）由草稿模型提议 token、目标模型验证；接受和校正流程决定是否保持目标分布。

## 数学与手算

设 B 个等长 T 的序列、L 层、H_kv 个 KV 头、头宽 d_h、每标量 s 字节，则缓存有效载荷为 2BLTH_kv d_h s。取 B=1、L=32、T=4096、H_kv=8、d_h=128、s=2，则为 512 MiB，尚未计分配开销。绝对位置 5 的查询可看键 0 到 5，即使本地查询行号是 0。稠密注意力每步完整重算长度 n 前缀是二次开销，复用缓存后当步为线性。

## 工程实践

测量首 token 时间（TTFT，从客户端测量时含排队）、逐 token 间延迟（ITL）、端到端延迟，以及单位墙钟时间的输出 token 吞吐量。按提示长度、输出长度和负载报告 p50/p95，并计超时。结构化解码（structured decoding）用整个 token 片段推进解析器状态，仅在接受状态允许 EOS。实验中候选 ["abc","abd"] 在前缀 "a" 后允许 "bc" 和 "bd"，拒绝 EOS 与 "z"。语法约束保证语法范围内的合法性，数据及模式语义仍应验证。

阅读共享实现中的 `cache_bytes and constrained_greedy`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## 阅读流式时间轨迹

若请求从 0 ms 开始，token 分别在 120、145、180 ms 到达，则 TTFT 为 120 ms，token 间隔为 25 和 35 ms。首 token 之后的平均每 token 时间为 (180−120)/(3−1)=30 ms。若服务在 185 ms 结束，端到端延迟为 185 ms。服务吞吐量用测量窗口内跨请求的总 token 数除以窗口时长。应明确报告请求级或 token 级分位数，因为把 token 间隔合并统计会给较长输出更多权重。

衡量复用效率时，区分请求内 KV 缓存和跨请求前缀复用（prefix reuse）。前缀复用需要兼容的 token ID、位置、模型状态和注意力语义。FlashAttention 改变稠密注意力计算方式，减少中间结果的内存流量。PagedAttention 改变缓存 KV 块的存放及寻址方式。归因性能变化前，分别测量预填充和解码。

## 面试题

1. 减少 KV 头为什么可能提高服务容量但并未降低 TTFT？约束解码后仍出现非法 JSON 如何排查？

[参考答案](Interview-Answers.CN.md#lesson-12)

## 一手参考资料

- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [PagedAttention](https://arxiv.org/abs/2309.06180)
- [Speculative decoding](https://arxiv.org/abs/2211.17192)
- [XGrammar](https://arxiv.org/abs/2411.15100)
