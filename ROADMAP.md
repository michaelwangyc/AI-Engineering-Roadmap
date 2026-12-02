# AI Engineer V2.0 · 30 天路线

每天 5 小时，含实作和英文面试。Day 7、14、21、24、28 各保留 2 小时调试、补弱或延迟复测，总计 10 小时缓冲。若进度落后，先延后 GraphRAG、复杂多 Agent、GRPO 深推导和高级多模态。

| Day | 主题 | 计划证据 |
| --- | --- | --- |
| 01 | 闭卷诊断、Transformer、Attention | 手算和独立实现，验证 mask、shape 和复杂度 |
| 02 | LLM 架构、训练及对齐 | 比较架构与 MoE、LoRA、RLHF/DPO/GRPO 应用边界 |
| 03 | 解码、KV cache、reasoning budget | 对比采样、log-prob、延迟与 token 用量 |
| 04 | BM25、Dense Retrieval、ANN/HNSW | 可运行检索基线 |
| 05 | Embedding、对比学习、重排 | 固定查询下比较 Recall@K 和 nDCG |
| 06 | RAG 摄入、文档解析、索引更新删除、过滤与引用 | 带权限、无答案处理和引用验证的流水线 |
| 07 | Context packing、模型选择、VLM 与图文检索入门 | 上下文消融、图文失败样例、周考 |
| 08 | Tool Calling、结构化生成 | Schema 校验与可测试 dispatcher |
| 09 | MCP 协议、生命周期、权限 | 受限、本地 MCP client/server |
| 10 | Planning、Workflow、ReAct | 确定性工作流与基本 ReAct |
| 11 | Harness、执行语义、状态机 | 带状态转移轨迹的运行时 |
| 12 | Event log、checkpoint、幂等、取消与补偿 | 模拟超时和重复调用后恢复；验证副作用次数 |
| 13 | Memory、Skills、上下文压缩 | 有作用域的记忆与技能加载测试 |
| 14 | 多 Agent 交接、Gateway 与路由 | 集成实验、回退路径和周考 |
| 15 | 检索与 Agent Eval、数据分层、泄漏和回归 | 固定任务集、评分规则、结果与过程指标 |
| 16 | 重复运行、配对比较、置信区间、Judge 校准 | 报告区间、分层表现和人工一致性 |
| 17 | 非可信内容边界、最小权限、工具与记忆防护 | 用无害固定样本验证越权拒绝和误拒绝 |
| 18 | 隔离、人工批准、故障注入 | 模拟工具下验证暂停、恢复、取消和超时 |
| 19 | Streaming、并发、缓存、版本及观测 | 可跟踪模型、检索和工具调用的 API |
| 20 | 预算、路由、质量与成本 | 质量、延迟、成本对照与回退阈值 |
| 21 | AgentForge 集成验收 | MVP、端到端回归、周考 |
| 22 | Benchmark 数据与对照定义 | 数据版本、预算、分层和基线规范 |
| 23 | 完整对照实验 | 固定配置的运行记录与分层结果 |
| 24 | 性能、失败与改进 | 失败归因、消融及复跑报告 |
| 25 | 发布与回归 | 可复现部署、英文文档、shadow/canary 与回滚演练 |
| 26 | LLM 与 RAG 面试 | 英文评分与补弱记录 |
| 27 | Agent 与 MCP 面试 | 英文评分与补弱记录 |
| 28 | Eval、安全与可靠性面试 | 英文周考与补弱记录 |
| 29 | 具体 JD 模拟面试 | 岗位差距、证据索引和复盘 |
| 30 | 综合面试、答辩与验收 | 最终能力报告与未通过项 |

## LLM Fundamentals learning sequence

Start with [LLM Fundamentals](01-AI-Engineering/01-LLM-Fundamentals/README.md) and [Lesson 01 — Language Modeling & LLM Fundamentals](01-AI-Engineering/01-LLM-Fundamentals/01-Language-Modeling.md) ([简体中文](01-AI-Engineering/01-LLM-Fundamentals/01-Language-Modeling.CN.md)). Use the chapter sequence to order the LLM material in Days 01–03. The day table describes planning targets. Pace the chapter using the entry check, practice and exit criteria.

## AgentForge

从 Day 1 累积组件。项目研究在工具失败、上下文受限、模型随机性与权限约束下，如何提高任务成功率并控制成本。暂定任务为软件工程知识检索及调用受限模拟工具，Day 22 冻结数据和条件。对照为 Direct LLM、确定性工作流、基本 ReAct、成熟框架基础实现及 AgentForge。固定任务、模型、工具和预算，无法固定的变量记录在报告中。

记录任务成功率、工具选择和参数准确率、Recall@K、nDCG、引用准确率、恢复率、重复副作用、合成越权样本通过率、误拒绝率、token、工具次数、P50/P95 和每成功任务成本。发布运行说明、基线配置、失败案例与实验局限。

课程材料按实际教学逐步写入 `01-AI-Engineering/`。参见 [课程标准](CURRICULUM_STANDARD.md)、[进度](PROGRESS.md) 和 [岗位能力矩阵](ROLE_COMPETENCY_MATRIX.md)。
