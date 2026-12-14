# A02 · 高级检索增强生成 · Advanced RAG

[English](A02-Advanced-RAG.md) · [简体中文](A02-Advanced-RAG.CN.md) · ← [A01-Information-Retrieval](A01-Information-Retrieval.CN.md) · [目录 / Index](README.CN.md) · [A03-Context-Engineering](A03-Context-Engineering.CN.md) →

## 概览与动机

手册写 reset，值班人员说 flush。检索增强生成（RAG）缺少原文时，提示词无法可靠引用它。

**先修** · [03-Embedding.CN](../00-Foundations/01-LLM-Fundamentals/03-Embedding.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_alias` 并论证一种设计改动。

## 工作机制

保留原始检索路径匹配精确标识符。用受控别名扩展再查一次。按文档编号合并，组装证据，把输出限制为带引用的原文片段。这种抽取式生成便于发现无依据输出。自由生成还需逐项检查断言是否由证据支持。

## 推导

不同检索器原始分数尺度不同。倒数排名融合（RRF）让返回文档的每个列表 L 投一票。位置 r 从 1 开始，缺席计零，加偏置 k 缩小首位优势。第一与第二权重比为 (k+2)/(k+1)。

```math
R(d)=\sum_{L:d\in L}\frac{1}{k+r_L(d)}
```

## 综合例题

查 cache flush 时原列表 d1、d4 平分，d1 在前。改写为 cache reset 后 d1 明确领先。取 k=60，d1 得 2/61=0.032787，d4 得 2/62=0.032258。单查 flush 时仅改写路径找到 d1，得 1/61。取正文并同时返回编号。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_alias
python3 -B - <<'PY'
from forge import *
a = Forge()
print(Forge().run("flush"))
a.db.close()
PY
```

Python 3.12 实测

```text
{'status': 'ok', 'trace': ['search', 'answer'], 'citation': 'd1', 'answer': 'cache reset restart worker'}
```

## 回归测试精读

分别跟踪 local 和 scores。每个列表的首个计数器必须清空。若跨列表保留，改写路径在排名前就继承了词面票数。分别检查 flush 与 cache flush 的两组排名。

```python
def test_alias(self):
    self.assertEqual(retrieve("flush", "blue", False), [])
    self.assertEqual(retrieve("flush", "blue"), ["d1"])
```

## 工程取舍与总结

别名可能抹掉意图，例如刷新日志。可用完整查询对有限候选重排（rerank），保留胜出片段供审计。重排无法救回缺失候选。相关列表还会重复放大共同错误。

## 独立练习

取 k=60，比较一次第一与两次第二。

## Interview · Advanced RAG

1. Why fuse ranks?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_alias`?
4. When does expansion hurt?
5. Why did flush miss?
6. Where would you rerank?
7. Compare one first place with two second places at k=60.

[Answers / 参考答案](Answers.CN.md#a02) · [Primary reading / 原始资料](https://doi.org/10.1145/1571941.1572114)

[English](A02-Advanced-RAG.md) · [简体中文](A02-Advanced-RAG.CN.md) · ← [A01-Information-Retrieval](A01-Information-Retrieval.CN.md) · [目录 / Index](README.CN.md) · [A03-Context-Engineering](A03-Context-Engineering.CN.md) →
