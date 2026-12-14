# A01 · 信息检索 · Information Retrieval

[English](A01-Information-Retrieval.md) · [简体中文](A01-Information-Retrieval.CN.md) · ← [Index](README.CN.md) · [目录 / Index](README.CN.md) · [A02-Advanced-RAG](A02-Advanced-RAG.CN.md) →

## 概览与动机

为什么查缓存看板却返回重置步骤？信息检索（Information Retrieval）把查询映射为有序证据。高频词可能淹没真正区分文档的线索。

**先修** · [03-Embedding.CN](../00-Foundations/01-LLM-Fundamentals/03-Embedding.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_rank` 并论证一种设计改动。

## 工作机制

为每个词建立指向文档编号的倒排表（posting list）。先与租户可见集合求交，再计算统计量。小语料直接扫描可见行也得到相同计数。这里重复查询词没有提供独立证据，因此每个命中词只计一次。

## 推导

可见文档数为 N，文档频率为 f。补一篇虚拟命中文档，得到概率 (f+1)/(N+1)。取负自然对数，让罕见事件提供更多信息。加一保证所有文档都有的词仍有贡献。对查询 Q 与文档 D 的交集累加这些无量纲权重。

```math
s(D,Q)=\sum_{t\in D\cap Q}\left(1+\ln\frac{N+1}{f_t+1}\right)
```

## 综合例题

蓝租户可见 d1、d2、d4。查 cache dashboard 时，cache 出现于两篇，dashboard 仅一篇。d1 得 1+ln(4/3)=1.28768，d4 再加 1+ln(2)=1.69315，合计 2.98083。只有 d4 两词齐全。服务先返回编号再读取正文。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_rank
python3 -B - <<'PY'
from forge import *
a = Forge()
print(retrieve("cache dashboard","blue",False))
a.db.close()
PY
```

Python 3.12 实测

```text
['d4', 'd1']
```

## 回归测试精读

对比扫描与倒排索引。插入与 d1 同词的 d5，新增行会改变 N 及文档频率，旧结果的得分也可能改变。更新索引版本时同时使分数缓存失效。

```python
def test_rank(self):
    self.assertEqual(retrieve("cache metrics", "blue"), ["d4","d1"])
    self.assertEqual(retrieve("cache", "red"), ["d3"])
```

## 工程取舍与总结

长文更容易碰巧命中，可引入 BM25 长度归一化。向量检索（Embedding Search）能召回改写，但增加索引刷新和权限过滤成本。平分时按编号稳定排序，保证分页可复现。

## 独立练习

去掉 dashboard 后，预测排序。

## Interview · Information Retrieval

1. Why weight rare terms?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_rank`?
4. When would you normalize length?
5. Why does cache return d1?
6. How would you isolate indexes?
7. Remove dashboard and predict the order.

[Answers / 参考答案](Answers.CN.md#a01) · [Primary reading / 原始资料](https://nlp.stanford.edu/IR-book/html/htmledition/inverse-document-frequency-1.html)

[English](A01-Information-Retrieval.md) · [简体中文](A01-Information-Retrieval.CN.md) · ← [Index](README.CN.md) · [目录 / Index](README.CN.md) · [A02-Advanced-RAG](A02-Advanced-RAG.CN.md) →
