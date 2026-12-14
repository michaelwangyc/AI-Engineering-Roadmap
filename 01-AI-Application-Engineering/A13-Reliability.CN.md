# A13 · 可靠性工程 · Reliability

[English](A13-Reliability.md) · [简体中文](A13-Reliability.CN.md) · ← [A12-Application-Security](A12-Application-Security.CN.md) · [目录 / Index](README.CN.md) · [Index](README.CN.md) →

## 概览与动机

工单插入前后的超时对调用方看起来一样。可靠性（Reliability）取决于结果不确定时能否安全重复意图。

**先修** · [11-Distributed-Systems-Fundamentals.CN](../00-Foundations/03-Computer-Systems/11-Distributed-Systems-Fundamentals.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_replay` 并论证一种设计改动。

## 工作机制

写入前选择稳定请求编号。在事务内以租户和请求组成唯一键插入。比较已存用户、查询与文档和本次载荷。相同重试复用原行，载荷改变返回冲突。重启后先重开原数据库再试。

## 推导

每次独立超时概率 q，最多两次尝试。首次必执行，第二次概率为 q。两次都超时才收不到明确回复。尝试数和提交行数分开统计。

```math
\mathbb E[N]=1(1-q)+2q=1+q,\qquad P(\text{unresolved})=q^2
```

## 综合例题

假设 q=0.2，期望 1.2 次尝试，未决概率 0.04。确定性 after 故障中首次提交一行却丢失回复。第二次看到同键返回成功。两次尝试仅一张工单。仅尝试一次时已有记录但调用方看到 unknown。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_replay
python3 -B - <<'PY'
from forge import *
a = Forge()
print(a.run("disk",skill="ticket",scopes=["read","write"],fault="after"))
a.db.close()
PY
```

Python 3.12 实测

```text
{'status': 'ok', 'trace': ['search', 'ticket', 'timeout', 'ticket'], 'citation': 'd2', 'answer': 'disk alert rotate logs'}
```

## 回归测试精读

用临时文件运行重放测试。关闭第一个连接可排除进程内连接状态造成的去重。第二次换请求键，解释为何在此契约下新增一行是合理的。

```python
def test_replay(self):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"db"
        a = Forge(path)
        self.assertEqual(a.run("disk",steps=1,fault="after",**WRITE)["status"],"unknown")
        a.db.close()
        b = Forge(path)
        self.addCleanup(b.db.close)
        self.assertEqual(b.run("disk",**WRITE)["status"],"ok")
        self.assertEqual(b.run("cache",**WRITE)["status"],"conflict")
        self.assertEqual(b.db.execute("SELECT count(*) FROM tickets").fetchone()[0],1)
```

## 工程取舍与总结

相关故障会破坏平方估计。可增加随机抖动、重试预算和熔断器。SQLite 唯一性只保护本地行。外部副作用需下游去重或对账。重放仍会刷新本地记忆。

## 独立练习

首次超时概率仍为 0.2，已超时条件下第二次超时概率 0.9，重新计算。

## Interview · Reliability

1. What does idempotency cover?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_replay`?
4. When do retries amplify failure?
5. Why did replay conflict?
6. How would you extend this to external tools?
7. If the second timeout probability given the first is 0.9, keep the first at 0.2. Recompute.

[Answers / 参考答案](Answers.CN.md#a13) · [Primary reading / 原始资料](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)

[English](A13-Reliability.md) · [简体中文](A13-Reliability.CN.md) · ← [A12-Application-Security](A12-Application-Security.CN.md) · [目录 / Index](README.CN.md) · [Index](README.CN.md) →
