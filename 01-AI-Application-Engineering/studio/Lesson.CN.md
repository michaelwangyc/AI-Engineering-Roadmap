# A02.03 · 当文档编号决定答案

[English](Lesson.md) · [简体中文](Lesson.CN.md) · [Course](../Course.CN.md) · [Index](../README.CN.md)

值班人员要找缓存重置步骤，输入 “cache flush”。一次迁移保留全部文字、租户与权限，助手却开始引用监控看板。相关性看板显示本题 Recall@2 满分。你有 100 分钟复现事故、定位故障边界，并提出发布测试。

## 1 · 看代码前先冻结意图（10 分钟）

假设团队约定 flush 表示 reset。这条约定提供本题的标准动作。不能从搜索请求推断用户授权执行重置。实验只读文档。可复习 [A01](../A01-Information-Retrieval.CN.md) 的词项打分和 [F04](../../00-Foundations/04-AI-Evaluation/08-AB-Testing-and-Paired-Evaluation.CN.md) 的配对比较。

| Original ID | Tenant | Content |
|---|---|---|
| d1 | blue | cache reset restart worker |
| d2 | blue | disk alert rotate logs |
| d3 | red | cache reset private runbook |
| d4 | blue | cache metrics inspect dashboard |

画两份表，第二份只互换 d1 与 d4 的标签。在两份表中分别划出能回答问题的句子。如果两版都把 d1 当标准，迁移后评测会奖励错误句子。应保留稳定语义标签，或把新旧编号映射与语料快照一同保存。

## 2 · 重建每一路排名（20 分钟）

先按蓝租户过滤。红租户手册不能参与词频统计和证据装填。词面分支只给不同的命中词计分。三条可见记录有两条含 cache，没有一条含 flush。加一条虚拟命中后，cache 权重为 1+ln(4/3)≈1.288。两条候选得分相同，按编号升序打破平局。

改写分支将 flush 替换为 reset。只有操作手册多得 1+ln(4/2)≈1.693，总分为 2.981。监控看板仍为 1.288。融合前改写分支的偏好很明确。用 R 表示重置，用 D 表示看板，按含义记录两份列表。

| Snapshot | Lexical | Rewritten |
|---|---|---|
| Original | R, D | R, D |
| Swapped | D, R | R, D |

## 3 · 找到信息丢失的位置（20 分钟）

词面分数与模型分数可能尺度不同。倒数排名融合（Reciprocal Rank Fusion，RRF）把每个分数替换成从 1 开始的名次的递减函数。L 为包含文档 d 的列表，r 为其位置，k 为非负平滑常量。缺席贡献零。第二升到第一多得的票数可以通分求出。
```math
S(d)=\sum_{L:d\in L}\frac{1}{k+r_L(d)},\qquad \Delta=\frac{1}{k+1}-\frac{1}{k+2}=\frac{1}{(k+1)(k+2)}
```

迁移前重置手册领先两倍差值。k=60 时领先 2/3782≈0.000529。迁移后两者都是 1/61+1/62≈0.032522。对任何允许的 k 都相等。词面分支把平分变成有序投票，融合又丢掉了改写分支的分差。最终编号决胜选中了看板。

每个片段四词加一个编号。五格证据包只能保留首位。R 仍在前两名，Recall@2 还是一。R 的倒数排名从 1 降至 1/2，首位正确性从一降到零。验证器可以准确无误地重读错误文档。在哪个更早的边界还有机会修复？

## 4 · 先构造反例，再修复（30 分钟）

写一个跨快照比较返回正文的测试，让它在原有的 [retrieve 和 pack](../../06-Projects/AgentForge/forge.py) 上失败。重排完成前保留两个候选。另写函数归一化查询别名，统计每篇候选命中的不同查询词数。若不同正文共享最高分则拒答。不得读取授权候选以外的内容。先预测 cache、cache dashboard 和 private 的结果，再对照 [ranking.py](ranking.py)。
```bash
cd 01-AI-Application-Engineering/studio
python3 -B ranking.py
python3 -B -m unittest -v
```

在 CPython 3.12.0 上使用上述四条记录实测。每格依次表示原始和交换后的决策。短横线表示拒答。[测试](test_ranking.py) 保留旧算法失败案例作为回归证据，并检查实验后语料已还原。

| Query | Original policy | Coverage policy |
|---|---|---|
| cache flush | R → D | R → R |
| cache dashboard | D → D | D → D |
| cache | R → D | – → – |
| storage | logs → logs | logs → logs |
| private | – → – | – → – |

干预只改变标签。各行是配对探针，不能当成独立流量样本。覆盖规则把 cache 的猜测换成两次拒答。如果用户经常用 cache 指代重置，服务体验可能变差。要单列歧义查询，测试澄清策略后再决定是否采用。

## 5 · 迁移到新事故（20 分钟）

加入一份可见的归档文档 cache reset obsolete instructions。现在最高分的两段正文命中相同查询词。设计考虑版本的规则，选择可信有效期来源，再测试替换日期之前的查询。不要为改善今天的结果而悄悄删除历史。

提交四份排名、手算、一条失败测试和发布建议。进入 A03 时把两个候选编号带入上下文预算实验，保持排序固定，区分装填损失和排序损失。

**Defense** · Could changing k fix this incident? If the two lexical ties shared an average rank, which document would win? What happens if you rerank after packing?

[答辩参考答案](Solutions.CN.md)
