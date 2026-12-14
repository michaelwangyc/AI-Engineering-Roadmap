# A11 · 应用评测 · Application Evaluation

[English](A11-Application-Evaluation.md) · [简体中文](A11-Application-Evaluation.CN.md) · ← [A10-Skills](A10-Skills.CN.md) · [目录 / Index](README.CN.md) · [A12-Application-Security](A12-Application-Security.CN.md) →

## 概览与动机

检索器在小样本中多成功三次。应用评测（Application Evaluation）追问正确证据是否到达最终答案，以及结论还有多大不确定性。

**先修** · [08-AB-Testing-and-Paired-Evaluation.CN](../00-Foundations/04-AI-Evaluation/08-AB-Testing-and-Paired-Evaluation.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_evaluation` 并论证一种设计改动。

## 工作机制

冻结查询与标准编号配对。只对七个可答任务评检索。前两名命中即得召回分。仅一个相关文档时理想折损增益为一，排名 r 命中得 1/log₂(1+r)，漏掉为零。八题任务指标还单独判断拒答。按查询配对两次运行。

## 推导

剔除平局。独立对称零假设下，n 个分歧各以一半概率偏向任一系统。n 为正且全胜时只有两种同样极端的分配。除以等可能分配总数，得到该情形的双侧符号检验概率。

```math
P(X=0\ \text{or}\ X=n)=\frac{\binom n0+\binom nn}{2^n}=2^{1-n}
```

## 综合例题

四次词面首位命中，Recall@2 与 nDCG@2 均为 4/7=0.5714。未知查询正确拒答。扩展使任务成功从 5/8 升至 8/8。五次平局后剩三胜，p=2/8=0.25。宣称泛化前先查别名字典。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_evaluation
python3 -B - <<'PY'
from forge import *
a = Forge()
print(__import__("experiment").sign_p(3,0))
a.db.close()
PY
```

Python 3.12 实测

```text
0.25
```

## 回归测试精读

读 p 值前先重建配对表。五题都对，三题改善，零退化，零共同失败。一次退化与一次改善可能在均值中抵消，却影响不同用户。

```python
def test_evaluation(self):
    from experiment import CASES, sign_p
    for query,gold in CASES:
        self.assertEqual(self.a.run(query).get("citation"),gold)
    self.assertEqual(sign_p(3,0),.25)
```

## 工程取舍与总结

flush 和 purge 共享意图，相关性削弱独立试验假设。调参前按意图切分，整组自助抽样（bootstrap）。同步跟踪延迟，避免忽略收益成本。

## 独立练习

把一次首位命中移到第二位，损失多少？

## Interview · Application Evaluation

1. Why pair queries?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_evaluation`?
4. Why separate abstention?
5. Why is perfect fixture accuracy weak evidence?
6. How would you build a holdout?
7. Move a single rank-one hit to rank two. What is lost?

[Answers / 参考答案](Answers.CN.md#a11) · [Primary reading / 原始资料](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html)

[English](A11-Application-Evaluation.md) · [简体中文](A11-Application-Evaluation.CN.md) · ← [A10-Skills](A10-Skills.CN.md) · [目录 / Index](README.CN.md) · [A12-Application-Security](A12-Application-Security.CN.md) →
