# 面试参考答案

## Lesson 01

[评估基础](01-Evaluation-Fundamentals.CN.md)

按目标总体加权并分层报告。罕见但严重的失败可能需要独立门槛。

Use weights representing the target population and report strata separately. Rare critical failures may require a separate gate.

**独立练习答案。** 变化为 .1(.50−.95)=−.045，结果为 .815。

The change is .1(.50−.95)=−.045, giving .815.

## Lesson 02

[数据集设计与划分](02-Dataset-Design-and-Data-Splitting.CN.md)

会。近重复和利用未来信息的特征仍可能存在。在拟合预处理前检查来源、时间戳和组标识。

Yes. Near duplicates and future-derived features can remain. Audit lineage, timestamps and group IDs before fitting preprocessing.

**独立练习答案。** 用户内按时间切分且特征遵守事件可用时间，可针对该问题。按组留出对应另一部署目标。

A chronological split within users targets this question if features respect event availability. A group holdout answers a different deployment question.

## Lesson 03

[分类与回归指标](03-Classification-and-Regression-Metrics.CN.md)

F1 分母为零。公开未定义情形的处理约定和分层数量，才能解释宏平均。

The F1 denominator is zero. Disclose the undefined convention and slice count so a macro average is interpretable.

**独立练习答案。** MAE 和 RMSE 翻倍；MSE 在平均前平方，所以变为四倍。

MAE and RMSE double; MSE quadruples because the square is applied before averaging.

## Lesson 04

[语言模型评估](04-Language-Model-Evaluation.CN.md)

事件单位和分母改变。应使用相同文本、兼容的边界约定，并考虑每字节对数似然等统一归一化方式。

The event unit and denominator change. Use identical text and a common normalization such as log likelihood per byte with compatible boundary conventions.

**独立练习答案。** 其对数损失为零却增加分母，正的平均损失下降，困惑度虚假改善。

Its log loss adds zero while increasing the denominator. Positive mean loss falls and reported perplexity improves spuriously.

## Lesson 05

[任务成功指标](05-Task-Success-Metrics.CN.md)

同时保留整体成功标记和独立原因标记。汇总失败时显式处理原因重叠。

Keep a joint success flag and independent reason flags. Overlapping causes must be handled explicitly when totaling failures.

**独立练习答案。** 任务成功率按一个任务计，尝试可靠性按所有尝试计。两种定义及成本都应公开。

For task success it is one task; for attempt reliability it is all attempts. Publish both definitions with costs.

## Lesson 06

[统计显著性](06-Statistical-Significance.CN.md)

它衡量数据与指定零假设的不相容程度。应另行报告效应大小、不确定性和实际意义阈值。

It measures incompatibility with the specified null. Report effect size, uncertainty and a practical threshold independently.

**独立练习答案。** 在可交换独立假设下 64 种中两种同等极端，结果 .03125。

Two of 64 patterns are at least as extreme, yielding .03125 under exchangeability and independence.

## Lesson 07

[置信区间](07-Confidence-Intervals.CN.md)

独立假设可能失效。可用独立用户为抽样单位或采用适合的聚类区间方法。

Independence may fail. Use independent users as sampling units or a suitable cluster-based procedure.

**独立练习答案。** 求解 n/(n+3.8416)>.95 得 n>72.99，至少 73 次。

Solving n/(n+3.8416)>.95 gives n>72.99, so 73 trials suffice.

## Lesson 08

[A/B 测试与配对评估](08-AB-Testing-and-Paired-Evaluation.CN.md)

保留超时配对，应用预先指定的评分规则。删除超时项会以完成为条件而改变估计目标。

Retain timed-out pairs and apply the prespecified outcome rule. Dropping them conditions on completion and changes the estimand.

**独立练习答案。** 会，共享队列容量或用户交互可能连接不同组。应隔离资源或考虑群组级随机化。

Yes. Shared queue capacity or interacting users can couple outcomes across groups. Define isolation or account for cluster-level assignment.

## Lesson 09

[基准测试设计](09-Benchmark-Design.CN.md)

对照目标负载验证输入长度、到达过程、缓存状态和重试行为。报告结论成立的条件。

Validate input lengths, arrivals, cache state and retry behavior against a target workload. Report conditions under which the comparison holds.

**独立练习答案。** 通常不等。分位数取决于所有样本排序，应合并原始观测或正确加权的分布。

Generally no. Quantiles depend on ranks across pooled samples, so merge raw observations or appropriately weighted distributions.

## Lesson 10

[延迟、吞吐与成本](10-Latency-Throughput-and-Cost.CN.md)

等待批次形成可能超出延迟期限。应在相同输入负载下测量完成率和达标率。

Waiting for batch formation can violate latency deadlines. Measure completion and deadline satisfaction under the same offered load.

**独立练习答案。** 报告零成功和总开支；有限比值未定义，不能报告每成功成本为零。

State zero successes and the total spend; the finite ratio is undefined. Never report zero cost per success.

## Lesson 11

[错误分析与回归测试](11-Error-Analysis-and-Regression-Testing.CN.md)

重复修复会针对已知用例适配。另取样本可估计向未知用例和失败变体的泛化。

Repeated fixes adapt to known cases. A separate sample estimates generalization to unseen cases and failure variants.

**独立练习答案。** 应应用预先指定的关键分层门槛。净计数对每项等权，可能掩盖不可接受的影响。

Apply a prespecified critical-slice gate. Net counts weight all tasks equally and may mask unacceptable impact.

## Lesson 12

[可复现性](12-Reproducibility.CN.md)

内核顺序、库版本、并发及外部服务都可能变化。应记录环境，并按指标设置合理容差。

Kernel order, library versions, concurrency and external services can vary. Record the environment and use tolerances appropriate to the metric.

**独立练习答案。** 应以同一冻结评分器重评保存的两套输出。对齐 ID 消除任务组成差异，无法控制评分漂移。

Rescore both saved outputs using one frozen scorer. Aligned IDs remove task-mix differences but do not control scoring drift.

## Lesson 13

[评估项目与面试](13-Evaluation-Project-and-Interview.CN.md)

检查配对失败、不确定性、成本和关键分层。依据预先规定的门槛决策，保留追踪以支持回滚诊断。

Inspect paired failures, uncertainty, cost and critical slices. Decide against prespecified gates and retain traces for rollback diagnosis.

**独立练习答案。** 报告配对质量变化、达标成功率、超时及分层结果，并说明负载与不确定性，明确记录未通过的门槛。

Show paired quality effects, qualified success, deadline misses and their slices, with workload and uncertainty. Record the failed gate explicitly.
