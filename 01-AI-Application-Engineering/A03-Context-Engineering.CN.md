# A03 · 上下文工程 · Context Engineering

[English](A03-Context-Engineering.md) · [简体中文](A03-Context-Engineering.CN.md) · ← [A02-Advanced-RAG](A02-Advanced-RAG.CN.md) · [目录 / Index](README.CN.md) · [A04-Multimodal-Applications](A04-Multimodal-Applications.CN.md) →

## 概览与动机

长历史挤掉引用后，答案失去出处。上下文工程（Context Engineering）要在有限输入空间内保留证据边界。

**先修** · [02-Tokenization.CN](../00-Foundations/01-LLM-Fundamentals/02-Tokenization.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_pack` 并论证一种设计改动。

## 工作机制

先预留指令、工具定义与输出空间。把段落和编号作为原子单元。按排名依次访问，接纳才扣费，超长就跳过，后面短段仍能入选。证据为空则拒答。

## 推导

共享窗口 W 个 token 槽位需容纳固定开销 H、输出预留 O 及段落成本 c。扣除前两项得到 B。用二元变量 x 选择段落，使独立相关价值 v 最大，就得到背包问题。实验用空格分词再加一个编号近似 token 数。

```math
\max_{x_i\in\{0,1\}}\sum_i v_i x_i,\qquad \sum_i c_i x_i\le B=W-H-O
```

## 综合例题

取 W=16、H=4、O=3，剩 9 格。每条样本四词加一个编号。放入 d1 剩四格，跳过 d2。W 提到 17 则两条都能放入。末词若改变指令含义就不能直接截断。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_pack
python3 -B - <<'PY'
from forge import *
a = Forge()
print(pack(["d1","d2"],9))
a.db.close()
PY
```

Python 3.12 实测

```text
['d1']
```

## 回归测试精读

运行 experiment.py 的预算扫描。分别记录装填前后的编号。相同检索却有不同回答率，可将问题定位到组装环节。单纯扩大候选池无法修复四格窗口。

```python
def test_pack(self):
    self.assertEqual(pack(["d1","d2"], 9), ["d1"])
    self.assertEqual(pack(["d1"], 4), [])
```

## 工程取舍与总结

顺序装填成本低。重复片段会破坏价值可加假设。可惩罚近似重复，并在长度固定时把答案移到中间做对照。生产中用目标分词器重算序列化消息。

## 独立练习

B=6，成本为 6、3、3，价值为 7、5、5，比较两种选择。

## Interview · Context Engineering

1. What is an atomic chunk?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_pack`?
4. When is greedy suboptimal?
5. Why did d2 vanish?
6. How would you enforce a hard window?
7. At B=6, try costs 6,3,3 and values 7,5,5.

[Answers / 参考答案](Answers.CN.md#a03) · [Primary reading / 原始资料](https://arxiv.org/abs/2307.03172)

[English](A03-Context-Engineering.md) · [简体中文](A03-Context-Engineering.CN.md) · ← [A02-Advanced-RAG](A02-Advanced-RAG.CN.md) · [目录 / Index](README.CN.md) · [A04-Multimodal-Applications](A04-Multimodal-Applications.CN.md) →
