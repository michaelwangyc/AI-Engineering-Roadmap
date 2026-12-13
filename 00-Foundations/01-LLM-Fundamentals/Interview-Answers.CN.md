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

## Expanded workbook

### 1. 语言建模 (Language modeling)

**Q01.** Multiply successive conditionals to get .01; NLL = -ln(.01) ≈ 4.60517. Logs turn products into sums and avoid underflow.

中文解析：依次相乘得 .01；负对数似然约 4.60517。对数将乘积变为求和并避免下溢。

**Q02.** MLE .75,.25,0; add-one 4/7,2/7,1/7. An unseen target otherwise has infinite NLL.

中文解析：MLE 为 .75,.25,0；加一平滑为 4/7,2/7,1/7。未见目标否则损失无穷。

**Q03.** NLL=-ln(.125)/2≈1.039721; PPL≈2.828427. Average over scored tokens.

中文解析：NLL≈1.039721；PPL≈2.828427，按计分 token 平均。

### 2. 分词 (Tokenization)

**Q04.** Words need large vocabularies and can be unknown; characters/bytes cover more inputs at longer lengths. Subwords reuse common pieces.

中文解析：单词词表大且存在未知词；字符/字节覆盖广但序列长；子词复用常见片段。

**Q05.** (97,98) count 4, reverse 2; merge into 256, then merge (256,256) into 257. ababab → [257,256].

中文解析：(97,98) 四次、反向两次；合并 256，再合并 (256,256) 为 257。ababab → [257,256]。

**Q06.** Compare model/tokenizer revisions, bytes, normalization, pre-tokenization, vocab mapping, merge ranks, special IDs and chat template; locate first divergence.

中文解析：比较版本、字节、规范化、预分词、词表映射、合并优先级、特殊 ID 和模板，定位首次差异。

### 3. 嵌入 (Embeddings)

**Q07.** Table [50000,768], output [4,10,768], 38.4M parameters and 76.8 MB decimal.

中文解析：表 [50000,768]、输出 [4,10,768]、3840 万参数、76.8 MB。

**Q08.** One-hot row selects a table row. Repeated IDs scatter-add gradients: [1,2]+[3,-1]=[4,1]. Output tying can add another gradient path.

中文解析：独热行选择表行，重复 ID 梯度散射相加为 [4,1]，共享输出层会增加梯度路径。

**Q09.** Token vectors are optimized in a language model; contextual hidden states incorporate context; retrieval embeddings are pooled and trained/evaluated for retrieval similarity.

中文解析：词元向量为语言模型训练；隐藏状态融合上下文；检索嵌入通常池化并针对检索训练评估。

### 4. 神经网络 (Neural networks)

**Q10.** (xW1+b1)W2+b2=x(W1W2)+(b1W2+b2). Nonlinearity breaks this equivalence.

中文解析：展开仍是一个仿射函数；非线性打破等价。

**Q11.** y=7,L=2, dL/dy=2,dL/dw=4,dL/db=2; with eta=.1, w'=2.6,b'=.8.

中文解析：y=7、L=2，对 y 导数 2，对 w 为 4，对 b 为 2；学习率 .1 更新为 2.6、.8。

**Q12.** Shared matrices act independently on each row; perturbing one position changes only that output row. Attention is the cross-position operation.

中文解析：共享矩阵独立作用于每行；扰动一位置只影响该行；Attention 才跨位置。

### 5. 自注意力 (Self-attention)

**Q13.** Q/K [6,64], V [6,32], scores [6,6], result [6,32]. A later projection may restore width 512.

中文解析：Q/K [6,64]、V [6,32]、分数 [6,6]、结果 [6,32]；后续投影可恢复宽512。

**Q14.** Each product has variance 1; sum of d_k independent products has variance d_k. Scaling by sqrt(d_k) restores variance 1; this is not a universal learned-distribution assumption.

中文解析：每项方差1，独立和方差 d_k；除平方根恢复方差1，不是对学习后分布的普适假设。

**Q15.** First output 10. Second scores [2,4], weights ≈[.119203,.880797], output ≈18.807971.

中文解析：首行10；第二行分数[2,4]，权重约[.119203,.880797]，输出约18.807971。

**Q16.** Perturb future K/V or IDs and check earlier outputs; use large finite logits and verify finite normalized rows and zero forbidden weights. Define fully masked row behavior.

中文解析：扰动未来 K/V 或 ID，确认较早输出不变；大有限 logits 下确认有限归一行与禁止权重为零；定义全屏蔽行。

### 6. 多头注意力 (Multi-head attention)

**Q17.** Head width 64, projection widths 1024/256/256. Q [B,16,T,64], KV [B,4,T,64]. Group size 4; floor(13/4)=3.

中文解析：头宽64，投影宽1024/256/256；Q与KV形状如上；组大小4，头13属于KV头3。

**Q18.** 2×1024²+2×1024×4×64=2,621,440. Full MHA has 4,194,304. Query distributions still number 16.

中文解析：GQA 2,621,440，MHA 4,194,304；仍有16个查询分布。

**Q19.** Use unique sentinel values for time and head indices, transpose [B,H,T,d_h] to [B,T,H,d_h] before reshape, and compare manual concatenation.

中文解析：为时间和头编号填哨兵值，先转置再 reshape，与手工拼接比较。

### 7. Transformer 模块 (Transformer blocks)

**Q20.** LN=[1,-1] (mean 1, variance 1); RMSNorm=[sqrt(2),0] (RMS sqrt(2)). RMSNorm does not center.

中文解析：LN=[1,-1]，RMSNorm=[sqrt(2),0]；RMSNorm 不去均值。

**Q21.** For y=x+F(x), J=I+J_F. Pre-norm preserves identity outside norm; post-norm multiplies by normalization Jacobian. Residuals help but do not guarantee stable gradients.

中文解析：雅可比为 I+J_F；Pre-Norm 保留归一化外恒等路径；Post-Norm 乘归一化雅可比。残差有助稳定但不保证。

**Q22.** 2dm=3,145,728 versus 3dm=4,718,592 without biases; gating multiplies two projected vectors elementwise.

中文解析：普通 3,145,728，门控 4,718,592，不计偏置；门控逐元素乘两个投影。

### 8. 位置与 RoPE (Positions and RoPE)

**Q23.** With row permutation P, Q/K/V become PQ/PK/PV, scores PSPᵀ and output PO. A fixed causal mask breaks arbitrary permutation equivariance.

中文解析：行置换使 Q/K/V 同置换，分数 PSPᵀ，输出 PO；固定因果掩码打破任意置换等变。

**Q24.** Rotations compose and transpose inverts them, so R_pᵀR_q=R_(q-p). The positional score depends on difference for fixed content; earlier layers may change the content.

中文解析：旋转相加、转置为逆，因此 R_pᵀR_q=R_(q-p)；内容固定时位置分数依赖差值，前面层可能改变内容。

**Q25.** Compare full logits with chunked logits at matching positions; old keys are already rotated; use correct absolute offsets for new Q/K and avoid re-rotating old keys.

中文解析：对比完整与分块 logits；旧 Key 已旋转，新 Q/K 用正确绝对偏移，不重复旋转缓存。

### 9. 现代架构 (Modern architectures)

**Q26.** Encoder can read bidirectionally; decoder causal self-attends; encoder-decoder also cross-attends from target queries to source keys/values. Evaluate task-specific training.

中文解析：Encoder 可双向读，Decoder 因果自注意，Encoder-Decoder 额外由目标查询读取来源 K/V；按任务训练评估。

**Q27.** Ignoring router: total 1B, nominal active 400M. All experts must remain accessible and a batch may activate all experts.

中文解析：忽略路由，总十亿，名义活跃四亿；全部专家仍需可访问，批次可能覆盖全部。

**Q28.** Check actual kernel support, dequantization, device placement, bandwidth, batch/context and precision fallback. Measure prefill/decode and quality separately.

中文解析：检查内核、反量化、设备布局、带宽、批次/上下文和精度回退；分别测 Prefill/Decode 与质量。

### 10. 输出与采样 (Output and decoding)

**Q29.** L=logsumexp(z)-z_y; gradient of logsumexp is softmax, so gradient=p-one_hot(y).

中文解析：损失为 LSE 减目标分数；LSE 导数为 Softmax，梯度为概率减独热目标。

**Q30.** Subtract 1000; probabilities ≈[.422319,.422319,.155362]. Loss ≈1.861995.

中文解析：减最大值，概率约[.422319,.422319,.155362]，损失约1.861995。

**Q31.** Top-k [.625,.375,0,0]; top-p [.526316,.315789,.157895,0] because first three have mass .95.

中文解析：Top-k 如左；Top-p 保留前三，质量 .95，归一化为 [.526316,.315789,.157895,0]。

**Q32.** Grammar and schema constrain syntax/types; external domain checks, authorization and side-effect controls are still necessary. Detect incomplete output with parser state and stop reason.

中文解析：语法与 Schema 限制格式类型；领域检查、授权与副作用控制仍在模型外，解析状态及停止原因识别不完整输出。

### 11. 训练与对齐 (Training and alignment)

**Q33.** Teacher forcing provides true prefixes; attention controls visibility; loss mask selects scored targets. Prompt may be visible but unscored.

中文解析：教师强制提供真实前缀，注意力控制可见，损失掩码控制计分；Prompt 可见但不计分。

**Q34.** (8+9)/(5+15)=.85; not the unweighted mean of 1.6 and .6.

中文解析：联合 .85，不是1.6与.6无权平均。

**Q35.** SFT uses demonstrations; DPO fixed preference pairs/reference; reward-model RL uses sampled responses/rewards; original GRPO uses group-relative reward signals without separate critic. Choose based on data, verifier and failures.

中文解析：SFT 示范；DPO 固定偏好对及参考；RLHF 采样奖励优化；原始 GRPO 组内相对奖励无需独立 Critic。按数据、验证器及失败选择。

**Q36.** Margin -1; loss softplus(.5)≈.974077; derivative -.5 sigmoid(.5)≈-.311230. Descent increases margin, not necessarily absolute chosen likelihood.

中文解析：margin=-1、损失≈.974077、导数≈-.311230；下降推动相对 margin 增大，不保证偏好绝对似然。

**Q37.** 16(4096+1024)=81,920 versus dense 4,194,304. QLoRA quantizes frozen base; adapter, activations and optimizer memory remain.

中文解析：81,920 对比稠密 4,194,304；QLoRA 量化冻结基座，适配器、激活和优化器内存仍在。

### 12. 推理与服务 (Inference and serving)

**Q38.** Prefill consumes four and selects first; next forward consumes first and selects second. Cache has five positions; second is not yet consumed.

中文解析：Prefill 消费4个并选第一；随后消费第一并选第二，缓存5位置，第二尚未消费。

**Q39.** 2×24×4×128×8192×2=402,653,184 bytes=384 MiB, excluding overhead.

中文解析：402,653,184 字节=384 MiB，不含分配开销。

**Q40.** Old projections are reused, but new queries still score allowed keys and read values. Dense per-step attention changes quadratic full-prefix to linear single-query work.

中文解析：复用旧投影，但新查询仍打分及读取历史；单步由完整前缀平方变为单查询线性。

**Q41.** Iteration scheduling interleaves requests; prefix reuses compatible state; paging manages KV allocation; FlashAttention reduces dense intermediate traffic; speculative decoding verifies draft proposals.

中文解析：迭代调度交错请求；前缀复用兼容状态；分页管理 KV；FlashAttention 减少中间访存；推测验证草稿。

**Q42.** TTFT100; ITLs25/30/35; TPOT30; E2E200 ms. Throughput needs total tokens over a wall-clock window.

中文解析：TTFT100、ITL25/30/35、TPOT30、E2E200 ms；吞吐需测窗口总 token。

### 13. 实现与排错 (Implementation and debugging)

**Q43.** Check split leakage, tokenizer fit, labels/masks, baseline and held-out curves; repeated-sequence fitting verifies training plumbing, not generalization.

中文解析：检查切分泄漏、Tokenizer 拟合、标签掩码、基线与留出曲线；重复序列拟合只验证训练流程。

**Q44.** Check absolute offsets, rectangular causal mask, cache length/head order; compare layer/token logits and one-token/chunk cases at fixed weights and dtype.

中文解析：检查绝对偏移、矩形因果掩码、缓存长度/头顺序；固定权重精度，逐层逐 token 比较单步与分块。

**Q45.** Target hardware, representative lengths/load, repeated latency distributions, fixed quality and config, synchronization, memory, queueing and timeouts; separate microbenchmark from service metrics.

中文解析：目标硬件、代表性长度负载、重复延迟分布、相同质量配置、同步、内存、排队超时；区分微基准与服务指标。

### 综合案例参考

1. 48条；长度翻倍24条；原长度KV头减半96条；两者同时变化48条。均为算术载荷上限，须预留实际开销。
2. 按长度并发批次版本分层，测排队、带宽、KV 分配驱逐、调度与内核。匹配负载复现，事先SLO失败且与上线相关则回滚。
3. 成本1.25与2；仅第二满足88成功约束，仍需满足延迟。比较配对结果、样本不确定性和任务类别。
4. 停止原因及解析器接受状态识别截断；完整后检查 Schema、领域规则及独立授权。有限重试，拒绝不完整/越权调用。
