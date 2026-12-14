# A07 · 智能体架构 · Agent Architecture

[English](A07-Agent-Architecture.md) · [简体中文](A07-Agent-Architecture.CN.md) · ← [A06-Model-Context-Protocol](A06-Model-Context-Protocol.CN.md) · [目录 / Index](README.CN.md) · [A08-Agent-Runtime](A08-Agent-Runtime.CN.md) →

## 概览与动机

快速路径漏掉 flush，较慢路径可以解析。智能体架构（Agent Architecture）决定哪些决策能随观测改变。

**先修** · [10-Latency-Throughput-and-Cost.CN](../00-Foundations/04-AI-Evaluation/10-Latency-Throughput-and-Cost.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_route` 并论证一种设计改动。

## 工作机制

分离策略、执行器和验证器。工作流预先固定转移。ReAct 式控制器可根据观测重新选动作。这里的确定性路由器用外部置信度选择词面检索或别名复核。验证器通过本地会话重读引用。一致性仅检查正文完整性。

## 推导

假定快速路径花一单位，复核花四单位，错误损失二十。若快速成功概率 p 已校准且复核完美，把期望错误损失加到快速成本。仅比较预算可承受的路径。解不等式得到置信阈值。

```math
1+20(1-p)\le4\iff 20p\ge17\iff p\ge0.85
```

## 综合例题

p=0.6 时快速期望成本为 9。四单位预算可复核并为 flush 找到 d1。三单位时保守策略拒答。p=0.9 时预测成本为 3，实际词面检索仍漏掉。这展示了假定校准的风险。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_route
python3 -B - <<'PY'
from forge import *
a = Forge()
print(assist(Forge(),"flush",.6,4))
a.db.close()
PY
```

Python 3.12 实测

```text
{'status': 'ok', 'trace': ['review', 'search', 'answer', 'verified'], 'citation': 'd1', 'answer': 'cache reset restart worker'}
```

## 回归测试精读

在 comparison.py 中比较 adaptive 和 review。四次词面命中提前结束，另四题各花一加四单位，合计 4+20=24。错误的非空答案会绕过回退，采用该策略前应加相关性检查。

```python
def test_route(self):
    self.assertEqual(route(.85,1),"fast")
    self.assertEqual(route(.6,3),"abstain")
    self.assertEqual(assist(self.a,"flush",.6,4)["trace"],["review","search","answer","verified"])
    self.assertEqual(assist(self.a,"flush",.9,4)["status"],"abstain")
```

## 工程取舍与总结

较大的推理模型可能消耗更多输出预算。分任务切片测量错误，计入拒答和验证时延。不能直接把模型自评分当作实测校准。

## 独立练习

复核错误率改为 5%，重算临界点。

## Interview · Agent Architecture

1. What does verification prove?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_route`?
4. When should review run?
5. Why did high confidence fail?
6. How would you replace the planner?
7. Give review a 5% error rate. Recompute the break-even point.

[Answers / 参考答案](Answers.CN.md#a07) · [Primary reading / 原始资料](https://arxiv.org/abs/2210.03629)

[English](A07-Agent-Architecture.md) · [简体中文](A07-Agent-Architecture.CN.md) · ← [A06-Model-Context-Protocol](A06-Model-Context-Protocol.CN.md) · [目录 / Index](README.CN.md) · [A08-Agent-Runtime](A08-Agent-Runtime.CN.md) →
