# I05 · 大语言模型推理引擎

[English](I05-LLM-Inference-Engine.md) · [简体中文](I05-LLM-Inference-Engine.CN.md) · [目录](README.CN.md) · [← I04](I04-PyTorch-Internals-and-AI-Compiler.CN.md) · [I06 →](I06-Distributed-Computing-for-AI.CN.md)

## 概览与学习目标

从 F01 解码器构建 CPU MiniVLLM 引擎。跟踪一次请求从接纳到释放最后一页，说明更改调度但保持贪心输出一致所需的不变量。

先修阅读 · [12-Inference-KV-Cache](../00-Foundations/01-LLM-Fundamentals/12-Inference-KV-Cache.CN.md) · [13-Implementation-Experiments](../00-Foundations/01-LLM-Fundamentals/13-Implementation-Experiments.CN.md)

## 原理与数据流

对比路径使用相同模型架构、词表、精度与权重。本实验以固定种子初始化同一小模型状态。预填充按块处理已知提示，写入各层 KV；解码喂入最后采样的 token，追加一个位置。提示最后一位 logits 已经预测第一个生成 token。若重复计入该 token，会引发缓存位置偏移。

## 推导与手算

```math
N_{pages}=\left\lceil(P+G-1)/S\right\rceil,\qquad M_{KV}=2LTH_{kv}d_hs
```

五 token 提示、八 token 输出预算至多实际缓存十二个位置。每页四位置时预留三页。逻辑位置七映射到第二页的槽三。该池物理保存紧凑 KV；等长组先汇聚为连续张量给 PyTorch 注意力。生产分页内核可直接按块表读取。汇聚复制与预先保守预留是 CPU 设计的明确成本。

## 代码实践

按执行顺序阅读 Engine.generate。接纳阶段预留最坏页数，单请求连空池都放不下时立即拒绝。每轮将缓存偏移与块宽相同的请求分组，避免静默填充导致因果掩码错误。完成的序列归还页，前向失败时 finally 负责释放。FIFO 接纳可能造成队头阻塞；大小感知调度需防止饥饿。

[MiniVLLM](../06-Projects/MiniVLLM/engine.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python ../06-Projects/MiniVLLM/engine.py
```

## 工程权衡与排错

连续接纳在调度轮次间补入新请求。分块预填充限制每个请求每轮工作量。跨请求前缀缓存还要求模型、token ID、位置、适配器及隔离策略匹配。FlashAttention 降低注意力中间量流量；推测解码生成候选，再由验证与校正维持目标抽样分布。量化影响有效载荷及精度，CUDA Graph 在兼容形状下以回放降低启动开销，结构化解码按解析状态屏蔽 token。vLLM、SGLang 与 TensorRT-LLM 集成不同内核和调度器，比较时须固定负载及约束。本项目实现 CPU 贪心分页与批处理，F01 另有有限语言解码参考。

## 推测、前缀复用与约束输出

若草稿模型对 A、B 给出 [.8,.2]，目标分布为 [.5,.5]，按 min(1,p/q) 接受候选。接受质量为 [.5,.2]；被拒绝的 .3 应按 p−q 的正残差归一化分给 B，才能恢复目标边际分布。语法掩码会改变目标分布，验证端须保持约定抽样语义。缓存前缀 K/V 可只读共享，若末页部分填充，分叉续写前需写时复制。MiniVLLM 的请求私有页避免该别名问题，其所有权测试可作为扩展前缀缓存的起点。

```math
a_i=\min(p_i,q_i),\qquad r_i=\frac{\max(p_i-q_i,0)}{\sum_j\max(p_j-q_j,0)}
```

## 独立练习与英文面试

设计一个能捕获缓存键重复旋转的测试，再设计一个能捕获失败后残留页的测试。

If the first emitted token is EOS, which resources can be reclaimed? Why is token parity insufficient to test a production scheduler?

若首次输出即 EOS，哪些资源可回收？为何 token 一致不足以验证生产调度器？

[独立参考答案](Interview-Answers.CN.md#i05) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://arxiv.org/abs/2309.06180) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [Speculative decoding](https://arxiv.org/abs/2211.17192) · [SGLang](https://arxiv.org/abs/2312.07104) · [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
