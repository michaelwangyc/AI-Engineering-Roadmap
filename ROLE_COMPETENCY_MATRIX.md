# AI Engineer 岗位能力矩阵

2026-12-01 查阅。以雇主招聘页或其招聘平台为来源。“索引存档”表示看到了雇主原 JD 的搜索索引，当前原页无法读取职位正文。岗位职责与课程映射为课程解读，面试题为训练用题。招聘状态和个人资格须按具体职位确认。

## 目标公司证据

| 公司 | 岗位及来源状态 | 级别证据 | JD 中的 AI 工作 | 能力 |
| --- | --- | --- | --- | --- |
| NVIDIA | [Software Engineer, Coding Agent Harness Engineering, JR2023749](https://nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite/job/Software-Engineer--Coding-Agent-Harness-Engineering----New-College-Grad-2026_JR2023749)，索引存档 | 标题明确 New College Grad 2026；当前开放状态未确认 | 修改 harness，分析架构与推理负载，用 eval 和 TTFT、ITL、吞吐量做实验 | C1、C4、C5、C7 |
| OpenAI | [Applied AI Engineer, Codex Core Agent](https://openai.com/careers/applied-ai-engineer-codex-core-agent-san-francisco/)，正文可读 | 未标明初级 | 长流程 agent、工具与上下文策略、回归评估及生产故障分析 | C2、C3、C4、C5、C7 |
| Apple | [Software Engineer, Agentic Evaluation, 200664500](https://jobs.apple.com/en-us/details/200664500/software-engineer-agentic-evaluation?team=APPST)，索引存档，原页显示职位不可用 | 未标明初级 | Siri 相关质量评估；离线、人工、A/B 和模型评分为偏好 | C5 |
| Amazon | [Software Development Engineer, Agentic AI, 10607195](https://www.amazon.jobs/en/jobs/10607195/software-development-engineer-agentic-ai)，正文可读 | SDE II，至少三年非实习开发经验 | AI 辅助开发流程、生成式 AI 集成与评估、生产问题归因 | C4、C5、C7 |
| Anthropic | [Applied AI Engineer, Enterprise](https://job-boards.greenhouse.io/anthropic/jobs/5057647008)，正文可读 | 能力描述列出 4+ 年技术经历 | LLM 原型与部署、agent、MCP、eval、轨迹分析 | C3、C4、C5、C7 |
| Google | 本次尚无可核验且符合本课程范围的具体 JD | 待核验 | 待核验 | — |
| Meta | 本次尚无可核验且符合本课程范围的具体 JD | 待核验 | 待核验 | — |
| Microsoft | 本次尚无可核验且符合本课程范围的具体 JD | 待核验 | 待核验 | — |

补充样本来自 [Accenture Federal Services 的 Generative AI Applications Engineer](https://job-boards.greenhouse.io/accenturefederalservices/jobs/4722621006)，正文可读，未标明初级。要求有生产应用经历，职责涉及 RAG、元数据、nDCG、工具编排、模型取舍、监控与回滚，对应 C2、C3、C5、C6、C7、C8。目标公司共取得五份岗位正文证据，其中两份来自索引存档，唯一明确 New Grad 的样本来自 NVIDIA 索引存档。多模态单列为课程目标，待具体岗位证据。

## 能力、作品与面试映射

| 能力与岗位方向 | [课程日](ROADMAP.md) | 原理 | 计划作品证据 | 英文追问 | 当前掌握与缺口 |
| --- | --- | --- | --- | --- | --- |
| C1 LLM 推理，LLM 应用 | 01–03、19–20 | Attention、缓存、采样、TTFT/ITL | Attention 实现与推理测量 | What increases time to first token? | 未评估，待诊断和基准 |
| C2 检索与上下文，Applied AI | 04–07 | BM25、ANN、重排、元数据、引用 | 固定集检索报告和引用测试 | When does lexical retrieval outperform dense retrieval? | 未评估，待检索对照 |
| C3 工具与 MCP，Agent | 08–09、17 | Schema、协议生命周期、授权 | Dispatcher 与受限 MCP 测试 | Where do you enforce tool authorization? | 未评估，待工具测试 |
| C4 执行与记忆，Agent Harness | 10–14 | 状态机、回放、幂等、记忆作用域 | 超时、恢复和取消轨迹 | How do you recover when the tool result is unknown? | 未评估，待恢复证据 |
| C5 Eval，Applied AI | 15–16、22–24 | 分层抽样、配对区间、Judge 偏差 | 数据集、基线和统计报告 | How would you assess a three-point gain? | 未评估，待受控实验 |
| C6 安全，AI 应用 | 17–18 | 信任边界、最小权限、人工批准 | 模拟越权拒绝与正常样例测试 | Which layer enforces the trust boundary? | 未评估，待验证隔离 |
| C7 生产与可靠性，AI Software | 18–21、24–25 | 观测、故障恢复、回滚、延迟与成本 | Trace、故障报告、发布回归 | How would you localize a regression in task success? | 未评估，待部署演练 |
| C8 模型选型与多模态，AI 应用 | 07、14、20 | 预算、路由、VLM | 成本质量对照及图文失败记录 | How would you choose a model for document images? | 未评估，多模态 JD 与实验待补 |

Day 29 前复核原链接和级别，优先补可读的初级岗位。新增岗位时记录链接、日期、级别、正文状态、明确职责或要求、课程能力编号和未覆盖项，再关联 [进度日志](PROGRESS.md) 的实际证据。
