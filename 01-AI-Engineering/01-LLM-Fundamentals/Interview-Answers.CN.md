# 面试参考答案

[English](Interview-Answers.md) | [简体中文](Interview-Answers.CN.md)

[章节目录](README.CN.md)

## Lesson 01

[题目](01-Language-Modeling.CN.md)

1. **自回归大语言模型（autoregressive LLM）预测什么？** 它预测给定可用前缀时下一个词元 ID 的条件分布。依次相乘各步的条件概率可得到序列概率。解码负责选择实际输出的续写。
2. **为什么目标要错开一个位置？** 每一行应预测输入前缀之后的词元。如果目标没有错开，模型可能因复制已看到的词元而得到更低的损失。无论是对标签做右移（right shift），还是分别对 logits 和标签做切片（slicing），都要验证两者按预期对齐。
3. **训练损失低得异常时，如何调试？** 检查带位置索引的一组输入与目标，并核对参与计分的词元数量。在评估模式（evaluation mode）下关闭 dropout（随机失活），修改严格位于选定行之后的一个词元，确认该行的 logits 在数值容差（numerical tolerance）内保持不变。如果 logits 发生变化，说明未来位置的信息可能传到了这一行。
4. **为什么长序列使用对数概率？** 大量很小的数相乘可能发生下溢（underflow）。对数概率可以相加，也便于把误差分解到各个词元。
5. **为什么表述流畅的事实错误也可能获得高概率？** 训练目标鼓励模型给学习到的分布中更可能出现的续写分配更高概率。下一词元概率衡量的是在该模型和前缀下续写有多合理。核实事实还需要关于该说法的证据。

## Lesson 02

[题目](02-Tokenization.CN.md)

1. token 数取决于具体字节、规范化、正则边界和合并优先级。将规范化文本、切分和 ID 与检查点（checkpoint）的词表、特殊 ID 和模板逐一核对。词表大小相同也可能有不同的行映射。

   **English rehearsal:** Token count depends on the exact bytes, normalization, regex boundaries and merge ranks. Compare normalized text, pieces and IDs against the checkpoint's vocabulary, special IDs and template. Equal vocabulary sizes do not imply matching rows.

## Lesson 03

[题目](03-Embedding.CN.md)

1. 独热行向量乘嵌入矩阵只选择一行。直接查表避免构造独热向量。共享后，同一参数接收查表和输出分类两处梯度，省掉第二份权重。

   **English rehearsal:** A one-hot row times the embedding matrix selects one row. Gather avoids materializing the one-hot vector. Tying makes one parameter receive both input lookup and output classification gradients and removes the second copy of the weights.

## Lesson 04

[题目](04-Neural-Networks.CN.md)

1. 仿射映射的复合仍是仿射映射；非线性激活使行为随输入变化。用非对称矩阵手算预期输出，或者测试输入和输出宽度不同的情形。

   **English rehearsal:** Affine composition stays affine; a nonlinear activation gives input-dependent behavior. Use a non-symmetric matrix and hand-computed expected output, or test with different input and output widths.

## Lesson 05

[题目](05-Self-Attention.CN.md)

1. 在独立且单位方差的假设下，缩放避免分数方差随宽度线性增长。只扰动最后一个值向量，前面各行必须保持不变；同时断言输出形状正确、最后一行能够改变。

   **English rehearsal:** Under the independent unit-variance model, scaling prevents score variance from increasing linearly with width. Perturb only the last value vector. Earlier outputs must stay fixed; verify the output shape and that the final row can change.

## Lesson 06

[题目](06-Multi-Head-Attention.CN.md)

1. 缓存大小随 KV 头数变化，而每个查询位置的每个查询头仍有一行权重。高效内核可在组内复用 K/V 的读取。

   **English rehearsal:** The cache scales with KV heads, while attention weights still have one row per query position per query head. Efficient kernels can reuse K/V reads across that head group.

## Lesson 07

[题目](07-Transformer-Block.CN.md)

1. 前置归一化在分支前处理，保留绕过分支的恒等路径。后置归一化处理残差求和结果。逐层记录残差和各分支的均方根与最大值，找到第一个突变层，再核查其精度和缩放。

   **English rehearsal:** Pre-norm normalizes before a branch, leaving an identity path around it. Post-norm normalizes the residual sum. Log per-layer RMS and maxima for the residual and each branch, then identify the first sharp change and check precision and scaling there.

## Lesson 08

[题目](08-Positional-Encoding-RoPE.CN.md)

1. 旋转在点积中按角差复合。解码时将位置计数重置为零会让新旧键的相位不一致。比较分块和完整前向的 logits 即可暴露问题。

   **English rehearsal:** Rotations compose by their angle difference inside the dot product. In decode, a position counter reset to zero applies inconsistent phases relative to existing keys. Compare chunked and full logits to expose the bug.

## Lesson 09

[题目](09-Modern-LLM-Architecture.CN.md)

1. 建立代表性的留出工作负载，在延迟、成本、内存约束下比较质量。控制任务数据和输出约束，公开提示模板和推理预算，计入重试和超时。活跃参数数目不能体现内存流量和通信。

   **English rehearsal:** Establish a representative held-out workload and compare quality against latency, cost and memory bounds. Control task data and output constraints, disclose prompt templates and reasoning budgets, and count retries and timeouts. Active parameter counts alone omit memory traffic and communication.

## Lesson 10

[题目](10-LM-Head-Softmax.CN.md)

1. 融合损失会计算稳定的 log-softmax。传入概率会把它当作 logits 再归一化。即使排序不变，温度也会改变概率质量分布，进而改变 top-p 候选集合大小。

   **English rehearsal:** The fused loss computes stable log-softmax. Passing probabilities applies a second normalization as though they were logits. Temperature changes probability mass and can change the size of the top-p set even when ranking stays fixed.

## Lesson 11

[题目](11-Training-Alignment.CN.md)

1. 有目标示范时使用 SFT，有相对偏好判断时采用偏好训练。打印对齐后的 ID、掩码和计分计数，验证未来 token 不变性，并在去重后的留出集上采用同一计分定义评估。

   **English rehearsal:** Use SFT with target demonstrations and preference tuning when relative judgments are available. Print aligned IDs, masks and scored counts, test future-token invariance, and evaluate a deduplicated held-out set with the same scoring definition.

## Lesson 12

[题目](12-Inference-KV-Cache.CN.md)

1. 较小的状态能容纳更多活跃请求，TTFT 还受排队、预填充和内核效率影响。检查采样器是否应用约束、EOS 掩码是否正确、停止原因，以及传输或预算是否截断了有效前缀。

   **English rehearsal:** Smaller state admits more live requests, while TTFT also depends on queueing, prefill and kernel efficiency. Check whether constraints reached the sampler, whether EOS was masked correctly, the stop reason, and whether transport or budget truncated a valid prefix.

## Lesson 13

[题目](13-Implementation-Experiments.CN.md)

1. 确认输入、模型状态和设备同步都一致。把分配、拼接和内核启动开销与注意力分别测量，再预热后扫描不同上下文及批量。报告端到端和各组件耗时。

   **English rehearsal:** Confirm identical inputs, model state and device synchronization. Profile allocation, concatenation and kernel launch overhead separately from attention, then sweep context and batch sizes with warm runs. Report end-to-end and component times.

## Lesson 14

[题目](14-Technical-Interview.CN.md)

1. 按上下文、并发量和解码批大小分层。检查 KV 字节数、页面分配与驱逐、内存带宽和解码调度。用相同负载对比旧版本。如果未通过事先约定的延迟或质量门槛，且回归随上线出现，应回滚并保留追踪记录。

   **English rehearsal:** Segment by context, concurrency and decode batch size. Check KV bytes, page allocation and eviction, memory bandwidth and decode scheduling. Compare against the prior version on the same workload. If an agreed latency or quality gate fails and the regression follows the rollout, revert while retaining traces for diagnosis.

2. Q 为 [B,H_q,T,d/H_q]，K/V 初始为 [B,H_kv,T,d/H_q]；组内共享后对每个查询头形成 [T,T] 权重，故显式权重随 T² 增长。输出拼接为 [B,T,d]。
3. 用 T=2、H_q=1 的手算结果验证形状和值；扰动未来值确认首行不变；用大 logits 验证减最大值后概率仍有限且和为一。
4. 结合停止原因与解析器接受状态标记截断；拒绝语法不合法的完整输出，然后单独应用模式和领域约束。
