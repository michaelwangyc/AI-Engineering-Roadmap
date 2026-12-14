# A10 · 技能封装 · Skills

[English](A10-Skills.md) · [简体中文](A10-Skills.CN.md) · ← [A09-Memory](A09-Memory.CN.md) · [目录 / Index](README.CN.md) · [A11-Application-Evaluation](A11-Application-Evaluation.CN.md) →

## 概览与动机

可复用的工单流程比查询需要更多权限。技能（Skill）封装流程、输入、权限和有界执行策略。

**先修** · [10-Networking-TCP-and-RPC.CN](../00-Foundations/03-Computer-Systems/10-Networking-TCP-and-RPC.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_skill` 并论证一种设计改动。

## 工作机制

在可信注册表中精确匹配技能名称。表中声明最终动作权限与尝试上限。检索是隐式依赖，因此检查调用者权限前要加入 read。外部指令不能进入注册表。未知名称在获取证据前拒绝。

## 推导

步骤 i 需要权限集合 S。持有 G 的调用者只有覆盖每一步才可能完成全流程。并集收集所有不同需求。差集找出缺失授权，重复读取不会重复计数。

```math
U=\bigcup_{i=1}^{m}S_i,\qquad \text{allow}\iff |U\setminus G|=0
```

## 综合例题

工单先读后写，并集有两项。仅写主体缺 read，差集大小为一，检索不会启动。两项都有时差集为空，技能最多允许两次尝试。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_skill
python3 -B - <<'PY'
from forge import *
a = Forge()
print(a.run("disk",skill="ticket",scopes=["write"]))
a.db.close()
PY
```

Python 3.12 实测

```text
{'status': 'denied', 'trace': []}
```

## 回归测试精读

跟踪未知名称的提前返回。若任意文本都能查找可调用对象，输入就能选择未经审核的行为。保持注册表封闭，每新增依赖都补一个负例。

```python
def test_skill(self):
    for options in [dict(skill="delete"),dict(skill="ticket"),dict(skill="ticket",scopes=["write"])]:
        self.assertEqual(self.a.run("disk",**options)["status"],"denied")
    self.assertEqual(self.count(),0)
```

## 工程取舍与总结

静态需求便于审查，却可能过度限制可选分支。拆分只读预览与提交，把批准绑定到版本和参数。注册表升级改变行为时应使旧批准失效。

## 独立练习

写前再读一次，需要几种授权？

## Interview · Skills

1. What is a skill contract?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_skill`?
4. When should you split a skill?
5. Why does write fail alone?
6. How would you upgrade safely?
7. Add a second read before writing. How many distinct grants remain?

[Answers / 参考答案](Answers.CN.md#a10) · [Primary reading / 原始资料](https://www.rfc-editor.org/rfc/rfc6749#section-3.3)

[English](A10-Skills.md) · [简体中文](A10-Skills.CN.md) · ← [A09-Memory](A09-Memory.CN.md) · [目录 / Index](README.CN.md) · [A11-Application-Evaluation](A11-Application-Evaluation.CN.md) →
