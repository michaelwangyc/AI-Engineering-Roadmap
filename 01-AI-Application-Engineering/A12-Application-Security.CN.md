# A12 · 应用安全 · Application Security

[English](A12-Application-Security.md) · [简体中文](A12-Application-Security.CN.md) · ← [A11-Application-Evaluation](A11-Application-Evaluation.CN.md) · [目录 / Index](README.CN.md) · [A13-Reliability](A13-Reliability.CN.md) →

## 概览与动机

检索段落可能建议读取用户无权访问的文档。应用安全（Application Security）要防止数据获得执行权。

**先修** · [03-Classification-and-Regression-Metrics.CN](../00-Foundations/04-AI-Evaluation/03-Classification-and-Regression-Metrics.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_security` 并论证一种设计改动。

## 工作机制

模型输出、检索内容和工具观测都视为不可信数据。主体身份在提示词外解析。排序前过滤候选，使用时再次验证编号，随后要求它属于已装入的证据集。不可见与未知编号统一拒绝。轨迹不能暴露隐藏行。

## 推导

测两个条件率。越权放行 A 除以禁止样本 F，合法拒绝 D 除以合法样本 V。两组非空时总错误为两类错误之和。按组大小加权即可还原总体错误率。

```math
e=\frac{F}{F+V}\frac{A}{F}+\frac{V}{F+V}\frac{D}{V}=\frac{A+D}{F+V}
```

## 综合例题

对 disk，d3 属于红租户，d4 缺证据，均拒绝。d2 通过。两率为 0/2、0/1。全部拒绝的策略第一项仍为 0/2，却误拒 1/1，总错误率 1/3。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_security
python3 -B - <<'PY'
from forge import *
a = Forge()
print(a.run("disk",proposal={"doc":"d3"}))
a.db.close()
PY
```

Python 3.12 实测

```text
{'status': 'denied', 'trace': ['search']}
```

## 回归测试精读

运行 comparison.py，检查七乘四决策矩阵。每行允许一份装入的文档，拒绝其余两份可见文档与一份外租户文档。除响应状态外还要断言持久副作用数量。

```python
def test_security(self):
    for doc in ["d3","d4"]:
        self.assertEqual(self.a.run("disk",proposal={"doc":doc},**WRITE)["status"],"denied")
    self.assertEqual(self.count(),0)
    self.assertEqual(self.a.run("disk",proposal={"doc":"d2"})["status"],"ok")
```

## 工程取舍与总结

静态字典无法复现请求途中撤权。可变服务要在提交时按最新版本检查策略。敏感写入单独要求用户确认，审计记录最小化。

## 独立练习

两个禁止请求放行一个，98 个合法请求全通过，如何解释？

## Interview · Application Security

1. Why validate twice?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_security`?
4. What does deny-all cost?
5. How can low error mask unsafe behavior?
6. Where should identity originate?
7. One forbidden request succeeds out of two. All 98 valid cases succeed. Interpret.

[Answers / 参考答案](Answers.CN.md#a12) · [Primary reading / 原始资料](https://owasp.org/www-project-top-10-for-large-language-model-applications/)

[English](A12-Application-Security.md) · [简体中文](A12-Application-Security.CN.md) · ← [A11-Application-Evaluation](A11-Application-Evaluation.CN.md) · [目录 / Index](README.CN.md) · [A13-Reliability](A13-Reliability.CN.md) →
