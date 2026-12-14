# A09 · 记忆管理 · Memory

[English](A09-Memory.md) · [简体中文](A09-Memory.CN.md) · ← [A08-Agent-Runtime](A08-Agent-Runtime.CN.md) · [目录 / Index](README.CN.md) · [A10-Skills](A10-Skills.CN.md) →

## 概览与动机

again 只有对特定时刻的特定用户才有意义。记忆（Memory）把先前的观测变为未来的检索候选。

**先修** · [12-Storage-Systems.CN](../00-Foundations/03-Computer-Systems/12-Storage-Systems.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_memory` 并论证一种设计改动。

## 工作机制

分离当前工作上下文和持久状态。按租户及用户存文档指针，避免复制正文。回忆时按当前归属重新解析指针。这里成功读取会刷新到期时间。拒绝的提议绝不能变成被记住的指令。

## 推导

写入时间 w、寿命 L 均以秒计，时刻 t 的年龄为 t−w。年龄严格小于 L 使到期边界排他。假设时钟单调，剩余有效时间下限为零。

```math
t-w<L\iff t<w+L,\qquad R(t)=\max(0,w+L-t)
```

## 综合例题

第 7 秒保存 disk，L=60，截止为 67。第 66 秒只读还剩一秒。若此时运行 again 还会回写，截止推至 126。到 126 严格比较失败。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_memory
python3 -B - <<'PY'
from forge import *
a = Forge()
print((a.run("disk",now=7)["citation"],a.recall("blue","u",67)))
a.db.close()
PY
```

Python 3.12 实测

```text
('d2', None)
```

## 回归测试精读

仅改变用户，保持租户不变。只以租户为键的缓存会返回他人最后一篇文档。双列条件属于保密契约的一部分。另行测试后续权限变化。

```python
def test_memory(self):
    self.a.run("disk",now=7)
    self.assertEqual(self.a.run("again",now=66)["citation"],"d2")
    for tenant,user in [("red","u"),("blue","v")]:
        self.assertIsNone(self.a.recall(tenant,user,10))
    self.assertIsNone(self.a.recall("blue","u",126))
```

## 工程取舍与总结

滑动过期（sliding expiry）可能无限续期。硬保留期限需要单独存创建时间、限制最大年龄并清理旧行。逻辑过期仍在磁盘留存数据。并发会话可能还需会话键。

## 独立练习

第 66 秒如果只调用 recall 会怎样？

## Interview · Memory

1. How does a pointer differ from a copy?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_memory`?
4. When is sliding expiry unsafe?
5. Why did a row survive 67?
6. How would you support multiple conversations?
7. What changes if the read at 66 is only recall?

[Answers / 参考答案](Answers.CN.md#a09) · [Primary reading / 原始资料](https://www.sqlite.org/lang_upsert.html)

[English](A09-Memory.md) · [简体中文](A09-Memory.CN.md) · ← [A08-Agent-Runtime](A08-Agent-Runtime.CN.md) · [目录 / Index](README.CN.md) · [A10-Skills](A10-Skills.CN.md) →
