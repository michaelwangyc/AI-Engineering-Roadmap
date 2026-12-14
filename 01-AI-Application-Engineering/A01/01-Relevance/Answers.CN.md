# A01.01 · 参考答案与评分说明

[English](Answers.md) · [简体中文](Answers.CN.md) · [A01](../../Course.CN.md) · [目录](../../README.CN.md) · [Lesson / 课文](README.CN.md)
## 作业示例

三次都输入“status”。第一条前文问缓存指标在哪里看，第二条问磁盘告警的维护步骤，第三条没有前文。每条单独编号，租户均为蓝组。虽然语料完全没有 status，前两条仍可依据明确需求标注。第三条的两个动作指向不同去处，需要追问。

```json
[
  {"id":"S1","query":"status","tenant":"blue","context":"cache metrics","action":"answer","evidence":{"d4":"inspect dashboard"}},
  {"id":"S2","query":"status","tenant":"blue","context":"disk alert","action":"answer","evidence":{"d2":"rotate logs"}},
  {"id":"S3","query":"status","tenant":"blue","context":"","action":"clarify","evidence":{}}
]
```

按 context 策略，前两行均得 (True, True, 1.0)。S3 得 (False, None, None)。规则只检查字面字符串 cache，因此对 status 选择拒答。成功率为 2/3，首位命中为 2/2。下面这条断言应失败。如果对所有无上下文且无结果的查询都改为澄清，也会改变 N。修改策略前先固定这个对照。

```python
from lab import predict
assert predict("status", "", "blue", "context") == ("clarify", [])
```

## 面试参考答案

1. 主题命中可能缺少下一步决策需要的证据。M 的重置页含 cache，却没给出监控位置。唯一卡片必须支持所问动作。

2. 宏平均给任务等权，(2/3 + 1)/2 = 5/6。汇总召回率给每次标准来源出现等权，(2+1)/(3+1) = 3/4。汇总时表现较差的任务权重是另一个的三倍。

3. 用带版本的任务编号作键。保留精确查询、允许的上下文、租户和语料版本。预测前拒绝重复编号。切分时将相关案例分组。

4. 可逆、比较成本低的浏览任务适合展示备选。单一动作且错误代价高时优先澄清。对相同意图比较完成数、额外轮次和错误动作。

5. 现有测试断言当前行为以记录缺陷。发布门槛需要独立标注的预期文档和调参前保留的另一种改写。分开统计故障复现与回归修复。

6. 运行器只把获准输入字段发给预测器。标注单独存储，由评分器按编号关联预测。本地函数签名便于代码审查，但同一 Python 进程无法防止预测器自行读取文件。

7. 保存多组联合充分证据。只要返回候选完整包含其中任意一组，证据检查就通过。若 d1 与 d4 都必需，只返回 d1 时文档召回率一半，完整证据得零分。单卡片界面可能需要合并卡片或升级处理。

[English](Answers.md) · [简体中文](Answers.CN.md) · [A01](../../Course.CN.md) · [目录](../../README.CN.md) · [Lesson / 课文](README.CN.md)
