# AgentForge · 运维助手

[English](README.md) · [课程](../../01-AI-Application-Engineering/README.CN.md) · [实测](../../01-AI-Application-Engineering/Quality-Audit.md)

## 复现

从仓库根目录开始。使用 CPython 3.12 标准库，保留 F04，无需联网或 API 密钥。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest -v
python3 -B experiment.py
python3 -B comparison.py
python3 -B - <<'PY'
from forge import Forge, assist
a = Forge()
print(assist(a, "flush", .6, 4, skill="ticket", request="incident-7",
             scopes=("read","write"), fault="after"))
print(a.db.execute("select count(*) from tickets").fetchone())
a.db.close()
PY
```

## 系统设计（System Design）

宿主提供可信租户、用户、请求编号与权限。复核路径把 flush 改写为 reset，在蓝租户分区内融合排名。五个词槽可容纳 d1 及编号。只有证据包内的提议才能进入工单事务。注入回复丢失后按同键重放。预期两次工单尝试、一行记录、验证通过的 d1。验证在事务后重读正文，不能回滚工单，也不能证明手册正确。

[核心](forge.py) 的 run 负责确定性执行，assist 负责路由与验证。[服务器](server.py) 以逐行 JSON 提供仅限蓝租户的本地 MCP 子集。集成验证器使用进程内会话。[测试](test_forge.py) 另行覆盖真实子进程和文件数据库重启。仅使用合成输入。样例在本地存储查询文本，未提供身份认证服务。

## 实验契约（Experiment Contract）

[实验](experiment.py) 冻结八组查询与编号，其中一道故意不可答。先仅改变别名扩展，再仅改变装填预算，最后在每种故障下改变尝试次数。[对照](comparison.py) 将词面检索定价为一个模拟单位，复核为四个。自适应路径仅在未命中时复核。验证通过的回答仍需匹配标准编号。单列拒答，仅 unknown 拒答算成功。所有调用使用固定观测，未调用付费模型、学习策略或生产传输。

## 项目答辩

解释引用准确率满分为何仍会漏题。演示结果未决与写入失败的区别。评价推理质量前，设计一个保留未见意图、固定模型、统一工具预算的实验。参见[参考答案](../../01-AI-Application-Engineering/Answers.CN.md#a11)。
