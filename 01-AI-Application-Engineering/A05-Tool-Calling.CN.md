# A05 · 工具调用 · Tool Calling

[English](A05-Tool-Calling.md) · [简体中文](A05-Tool-Calling.CN.md) · ← [A04-Multimodal-Applications](A04-Multimodal-Applications.CN.md) · [目录 / Index](README.CN.md) · [A06-Model-Context-Protocol](A06-Model-Context-Protocol.CN.md) →

## 概览与动机

模型提议了另一个工作区的真实编号。工具调用（Tool Calling）将操作提议和宿主执行决策分开。

**先修** · [05-Task-Success-Metrics.CN](../00-Foundations/04-AI-Evaluation/05-Task-Success-Metrics.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_schema` 并论证一种设计改动。

## 工作机制

解码为有类型对象，拒绝额外属性，从封闭注册表选择操作。模式（schema）约束结构。身份来自宿主，再检查资源归属，并要求所选编号在当前证据包内。跨写入边界前记录决策。

## 推导

测量条件漏斗。n 个提议中 s 个结构有效，其中 a 个获授权，再有 e 个执行正确。条件率相乘时相邻计数相消，无需独立假设。空阶段的比率记为未定义。

```math
P(E)=\frac{s}{n}\frac{a}{s}\frac{e}{a}=\frac{e}{n}
```

## 综合例题

给 disk 四个提议。空对象结构失败，d3 归属失败，d4 可见但超出上下文，d2 成功。s=3、a=1、e=1，3/4 乘 1/3 再乘 1 得 1/4。只看结构的看板会显示 75%。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_schema
python3 -B - <<'PY'
from forge import *
a = Forge()
print(Forge().run("disk",proposal={"doc":"d4"}))
a.db.close()
PY
```

Python 3.12 实测

```text
{'status': 'denied', 'trace': ['search']}
```

## 回归测试精读

跟踪异常边界。缺字段在访问文档字典前失败。结构正确的外租户编号稍后失败。外部接口合并两种错误，内部按类别计数。

```python
def test_schema(self):
    for args in ({}, {"doc":1}, {"doc":"d1","role":"admin"}, None):
        with self.assertRaises(ValueError):
            validate(args, "blue")
    with self.assertRaises(PermissionError):
        validate({"doc":"d3"}, "blue")
```

## 工程取舍与总结

约束解码（constrained decoding）减少语法错误，却无法推断租户策略。可修复的语法错误和权限拒绝要分开处理，对外响应隐藏被拒编号。

## 独立练习

再加一个有效 d2，重新计算。

## Interview · Tool Calling

1. Why separate syntax and authority?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_schema`?
4. When is retry safe?
5. Why reject visible d4?
6. Where should policy live?
7. Add a second valid d2 to the four proposals. Recompute.

[Answers / 参考答案](Answers.CN.md#a05) · [Primary reading / 原始资料](https://json-schema.org/draft/2020-12/json-schema-validation)

[English](A05-Tool-Calling.md) · [简体中文](A05-Tool-Calling.CN.md) · ← [A04-Multimodal-Applications](A04-Multimodal-Applications.CN.md) · [目录 / Index](README.CN.md) · [A06-Model-Context-Protocol](A06-Model-Context-Protocol.CN.md) →
