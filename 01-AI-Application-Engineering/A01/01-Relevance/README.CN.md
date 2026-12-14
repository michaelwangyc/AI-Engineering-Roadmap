# A01.01 · 什么样的检索结果才算相关？

[English](README.md) · [简体中文](README.CN.md) · [A01](../../Course.CN.md) · [目录](../../README.CN.md) · [Solutions / 参考答案](Answers.CN.md)
## 开场事故 · 10 分钟

你在为蓝组验收一个运维助手。上午九点，一位工程师刚问过“在哪儿看监控指标”；三分钟后，另一位工程师刚问过“重置步骤是什么”。两人都在搜索框输入 **cache**，首条结果都是“cache reset restart worker”。搜索团队展示了一片绿色的看板，两人需要的页面确实都在前两名里。

先不运行代码。假设界面只能显示一张卡片，写下这两个人分别应该看到什么。第三位工程师新开了一个会话，也只输入这个词。此时卡片上该放什么？保留这三个初始判断。稍后我们会用它们找出一种看起来很合理的评测方法的漏洞。

这是 Application 第一课。100 分钟后，你要能把一段对话转换成可测试的检索任务，在看不到排序时标注证据，推导三种指标，并用反例定位故障。先修是 Python 集合，以及 [F04 第 2 节](../../../00-Foundations/04-AI-Evaluation/02-Dataset-Design-and-Data-Splitting.CN.md) 中训练样本与测试案例的区别。无需安装向量数据库。

## 1 · 先决定标注对象 · 15 分钟

**查询（Query）** 是用户提交的文字。**信息需求（Information Need）** 是用户得到回答后就能推进工作的那个问题。**文档（Document）** 是检索系统返回的一个单元。**证据片段（Evidence Span）** 是能支持某项具体断言、可以指给别人看的最小原文。做这些区分很重要，因为系统可能找对了主题，却把人引向错误的下一步。

下面是 [AgentForge](../../../06-Projects/AgentForge/forge.py) 的完整合成语料。四条记录刻意缩得很短，方便穷举检查。这些样本文字不用于操作真实服务。

| ID | Tenant | Source text |
|---|---|---|
| d1 | blue | cache reset restart worker |
| d2 | blue | disk alert rotate logs |
| d3 | red | cache reset private runbook |
| d4 | blue | cache metrics inspect dashboard |

想象标注员只在 d1 中划出“cache”。这能支持“这条记录与缓存有关”，却不能支持“记录给出的动作是重启工作进程”。划出“restart worker”才同时给出了动作和对象。文档编号也要保留，否则读者无法确认这个动作属于哪个操作。长文档里如果去掉标题或条件会改变原意，就把它们一起保留。

现在可以相对于任务定义相关性（Relevance）。q 是输入字符串，c 是允许使用的前文，u 是经过认证的租户，V 是语料快照。这四项组成一个任务 x。快照内的 D 表示全部文档，A 表示 u 可见的子集。谓词 supports 由人判断，意思是文档 d 中的片段 e 是否足以支持所问的答案。本课先假设一篇文档能够独立支持完整回答。

```math
x=(q,c,u,V),\qquad A_u(V)\subseteq D(V)
```

```math
G(x)=\{d\in A_u(V)\mid \exists e\subseteq d,\ \operatorname{supports}(e,x)\}
```

G 是需求已明确时可接受的标准来源集合（Gold Set）。从左往右读公式，先限定调用者能看什么，再寻找支持答案的原文。即使 d3 的字面匹配完美，也不能返回给蓝组。如果一道题要合并两份文档才能回答，就需要另一种标注结构，例如记录哪些文档对联合起来才充分。否则检索系统只找回一半证据也可能得满分。

**停下来判断。** 如果前文是“查看缓存指标”，d1 属于蓝组，也含 cache，能入选吗？先写出它无法支持的那项断言再继续。

## 2 · 做一次标注工作坊 · 20 分钟

先不看系统输出，按以下规则标注。如果几种合理解释会导致不同动作，而且一个简短问题就能区分它们，选择**澄清（clarify）**。需求明确且有充分可见证据时，选择**回答（answer）**，写下所有合格来源及其原文。需求明确但缺少这类证据时，选择**拒答（abstain）**。开场案例可以问“你想查看监控指标，还是查找重置步骤？”这样用户能直接消除影响下一步决策的歧义。

请先在纸上完成下表。所有任务均属于蓝组。每行写下预期动作、文档编号、逐字证据和拒绝最接近候选的一个理由。F 的团队词汇表明确约定 flush 表示缓存重置。

| ID | Query | Prior context / 前文 |
|---|---|---|
| R | cache | Find the reset procedure / 查重置步骤 |
| M | cache | Where can I inspect cache metrics? / 在哪查看缓存指标 |
| C | cache | Empty session / 空会话 |
| F | flush | Team glossary means cache reset / 团队约定指缓存重置 |
| L | disk alert | What maintenance step is listed? / 列出了什么维护步骤 |
| P | private runbook | Find the private procedure / 查私有操作手册 |
| N | backup | Find the backup schedule / 查备份计划 |

现在打开[冻结标注](cases.json)。从任务编号到文档相关性判断的映射常称为 **qrels（相关性标注）**。本课文件还为每条任务增加了期望动作，为每个合格来源增加了一段原文。M 的 d4 给出“inspect dashboard”。d1 的文字没有说明去哪里看指标。C 的空证据对象表示策略要求先澄清。P 和 N 的空对象表示没有可支持的回答。只存空对象会抹掉两者的区别。

P 与 N 面向用户做相同决定，原因却不同。前者所求来源存在于可见集合之外，后者在整个语料中都不存在。对外拒答无需透露私有记录是否存在。可用合成数据或经过授权的审计流程分析这种区别。大型语料里，没评过的文档要保留“未判断”状态。本题能断言 N 没有依据，是因为四条记录都已查过。

### 处理一个真实可能发生的分歧

考虑 C 的两个**示意标注**。标注员甲认为两篇缓存文档都可以，因为用户也许只是浏览。乙要求澄清，因为助手只能展示一张给出操作建议的卡片。先别投票，先问评分规则针对哪种界面。浏览界面下两页都可能有用；本课的一张卡片只能建议一个动作，两种解释就发生冲突。记录乙的判断与理由，在看模型排行榜之前，把澄清后的规则应用到全部同类任务。这里没有采集真人标注数据。

第二个陷阱是把查询字符串当成字典键。把 R、M、C 都写进 cache 这个键，最后一次写入会覆盖前两个判断。更糟的是，最后留下什么标签取决于文件顺序。应以任务编号为主键。后续切分评测集时，还应把紧密相关的变体分组，避免同一事件泄漏到不同集合。

## 3 · 从界面约束推导评分公式 · 20 分钟

把 M 的排查分成三步。先问监控看板是否进入了候选列表。再问它是否赢得唯一的展示位。最后问助手是否本来就应该展示结果。每个问题的分母都需要单独考虑。

对可答任务 i，将返回列表按优先级排列。令 S 表示前 k 个位置中不同文档编号构成的集合。每找回一份标准文档就加一分，最多只能得到标准文档总数那么多分。除以这个最大值，就能把标准来源数量不同的任务放到相同的零到一尺度上。这就是单题的**召回率（Recall@k）**。

```math
r_i(k)=\frac{|G_i\cap S_i(k)|}{|G_i|},\qquad h_i=\mathbf{1}[G_i\cap S_i(1)\ne\varnothing]
```

指示量 h 是**首位命中（Hit@1）**，任一合格来源赢得卡片就得一分。若某题有两份可互换来源，首位只返回其中一份，命中为一，首位召回率却只有一半。本数据每个可答任务只有一个标准来源，所以这两个数恰好相等。用 Python 时先取前 k 个位置，再转成集合。反过来去重再截断会让重复结果凭空获得额外位置。

令 B 包含四个可答任务 R、M、F、L。**宏平均（Macro Average）** 给每个任务相同权重。其他三题的召回率分母是零。强行记零会惩罚正确拒答，强行记一又可能奖励总是展示答案的系统。因此这些行另评动作。

```math
\overline{r}(k)=\frac{1}{|B|}\sum_{i\in B}r_i(k),\qquad H_1=\frac{1}{|B|}\sum_{i\in B}h_i
```

设总任务数为 n，a 为要求的动作，带帽的 a 为预测动作，L 为返回列表。本课界面在澄清或拒答时不返回文档。将每题两个二元条件相乘，就能定义成功与否，只有两个条件同时成立时乘积才为一。对全体任务平均得到任务成功率 T。

```math
s_i=\mathbf{1}[\hat a_i=a_i]\begin{cases}h_i&i\in B\\ \mathbf{1}[|L_i|=0]&i\notin B\end{cases},\qquad T=\frac{1}{n}\sum_{i=1}^{n}s_i
```

### 手算别名策略

别名策略（alias）保留原查询，再用已知别名做第二次检索，例如 flush → reset。它忽略前文。查 cache 时，两条可见缓存记录都命中这个词，现有实现用编号升序打破平局。因此 R 和 M 都返回 d1、d4。请先自己逐行写下三个分数，再核对这份账本。

| Task | Required / 应有动作 | Returned / 返回 | Recall@2 | Hit@1 | Success |
|---|---|---|---:|---:|---:|
| R | answer d1 | d1, d4 | 1 | 1 | 1 |
| M | answer d4 | d1, d4 | 1 | 0 | 0 |
| C | clarify | d1, d4 | — | — | 0 |
| F | answer d1 | d1 | 1 | 1 | 1 |
| L | answer d2 | d2 | 1 | 1 | 1 |
| P | abstain | empty | — | — | 1 |
| N | abstain | empty | — | — | 1 |

召回率列相加得 4/4，首位列得 3/4，最后一列为 (1+0+0+1+1+1+1)/7 = 5/7 ≈ 71.43%。增大 k 已经无法再提高召回率。下一步实验要分别改变 M 的排序与 C 的动作。单纯扩充索引无法直接解决这两个问题。

## 4 · 先实现，再逐项改变决策 · 25 分钟

在仓库中使用 CPython 3.12 和标准库。先别打开参考解，在草稿文件中实现 score。按顺序返回任务是否成功、首位命中、前两位召回率。未定义指标用 None。列表任何位置出现越权文档都应报错，包括第二位以后。即使没有显示在屏幕上，下游仍可能记录候选。

```python
row = {"tenant": "blue", "action": "answer",
       "evidence": {"d4": "inspect dashboard"}}
assert score(row, "answer", ["d1", "d4"]) == (False, False, 1.0)
row = {"tenant": "blue", "action": "clarify", "evidence": {}}
assert score(row, "abstain", []) == (False, None, None)
```

对照 [lab.py](lab.py) 检查实现。先读 validate，再读 predict。校验器能核实引用子串确实属于可见文档，却无法判断真实子串是否足以支持所求断言。例如把“inspect dashboard”换成“cache”仍能通过子串检查。这就是自动校验之后仍需人工标注的原因。

找出预测与评测之间的边界。predict 接收查询、上下文、租户和策略名。如果整行传入，就会把期望动作与证据交给预测器，模型只要抄答案就能得满分。这里连前文都是合成的，含有很强的关键词提示。因此实验适合研究机制，用来证明鲁棒性则证据不足。

从仓库根目录运行。实验直接导入 AgentForge 已有检索器，不联网，也不创建工单。

```bash
cd 01-AI-Application-Engineering/A01/01-Relevance
python3 -B -m unittest -v
python3 -B lab.py
```

以下是 CPython 3.12.0 的确定性实测结果。每种策略都处理同样七题。八个[回归测试](test_lab.py)全部通过。本实验没有测延迟或真实模型质量。

| Policy | Success | Hit@1 | Mean Recall@2 | Failed IDs |
|---|---:|---:|---:|---|
| literal | 4/7 | 2/4 | 0.75 | M, C, F |
| alias | 5/7 | 3/4 | 1.00 | M, C |
| expand | 6/7 | 4/4 | 1.00 | C |
| context | 7/7 | 4/4 | 1.00 | — |

**literal → alias。** F 没有字面命中。增加别名分支后找回 d1。标准标注保持不变。一个可答任务从零变一，所以平均召回率增加 1/4，总成功率增加 1/7。

**alias → expand。** 将前文追加到查询。M 的 metrics 现在能区分 d4，使它从第二移到第一。原本两篇就都在前两名，因此召回率不变恰好符合预期。真实对话中，追加无关历史也可能把过时需求推到前面。

**expand → context。** 查询恰好为 cache 且前文为空时选择澄清。这修复了 C，没有改变任何可答任务的检索。代码只输出动作标签，没有生成追问，也没有验证用户在下一轮能否解决歧义。

## 5 · 主动击破满分 · 10 分钟

留在实验目录。新用户想看指标，却说了“telemetry”。先预测胜者，再运行下面的代码。这道探针题不并入冻结的七题。

```bash
python3 -B - <<'PY'
from lab import predict
print(predict("cache", "telemetry", "blue", "context"))
PY
```

实测返回 `('answer', ['d1', 'd4'])`。语料与别名表都不认识 telemetry。两篇都只命中 cache，于是 d1 又赢了。阅读 test_unseen_paraphrase。它通过意味着失败可以复现。提出修复后，要把测试改为要求 d4，并在评价修复前再加入一种没见过的表达。

回到开场。第一位需要 d4，第二位需要 d1，第三位需要澄清。有效的检索实验必须在输入字符串相同时仍然保留三项任务。将冻结案例带到 A01.02。构建倒排表时，先检查在相同分词条件下候选集合是否与直接扫描一致，再判断结果变化是否来自排序规则。

## 独立作业与英文答辩

提交一个新歧义查询在三种上下文下的标注文件、一份手算账本和一条失败回归。满分十分。证据和动作标注有依据得三分，分母及中间值正确得三分，失败可复现得两分，能解释什么证据会改变发布决定得两分。出现越权来源则本次运行无效。换一种表述仍能独立完成后再记为掌握。

1. Why can a relevant document be a poor first answer?
2. Two tasks have three and one acceptable documents. You retrieve two and one respectively. Derive macro and pooled recall.
3. How would you prevent two identical queries from overwriting different judgments?
4. When should a product show alternatives instead of asking a question?
5. Why can the telemetry test pass while the assistant is wrong?
6. Design a boundary that prevents labels from reaching the retriever.
7. How would you score a task that needs both a procedure and a separate prerequisite?

## 延伸阅读

[斯坦福信息检索教材，系统评测](https://nlp.stanford.edu/IR-book/html/htmledition/information-retrieval-system-evaluation-1.html) · [TREC 相关性标注](https://trec.nist.gov/data/qrels_eng/)。对照主题编号与本课任务编号。要表达澄清和授权，还需哪些字段？

[English](README.md) · [简体中文](README.CN.md) · [A01](../../Course.CN.md) · [目录](../../README.CN.md) · [Solutions / 参考答案](Answers.CN.md)
