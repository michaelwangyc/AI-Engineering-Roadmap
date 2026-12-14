# A06 · 模型上下文协议 · Model Context Protocol

[English](A06-Model-Context-Protocol.md) · [简体中文](A06-Model-Context-Protocol.CN.md) · ← [A05-Tool-Calling](A05-Tool-Calling.CN.md) · [目录 / Index](README.CN.md) · [A07-Agent-Architecture](A07-Agent-Architecture.CN.md) →

## 概览与动机

客户端在服务器就绪前发现工具。模型上下文协议（MCP）为宿主与工具服务器提供明确的会话生命周期。

**先修** · [10-Networking-TCP-and-RPC.CN](../00-Foundations/03-Computer-Systems/10-Networking-TCP-and-RPC.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_stdio` 并论证一种设计改动。

## 工作机制

每个服务连接使用独立客户端。initialize 携带协议版本、能力和客户端身份。检查协商版本与工具能力，再发送无编号的 notifications/initialized。通过 tools/list 发现 inputSchema。将 tools/call 绑定到会话，按编号关联响应。标准输入输出传输时诊断信息不能写入 stdout。

## 推导

串行交换中 q 表示请求数，u 表示单向通知数。每个完成的请求有一条响应。分别数出站和入站 JSON 行就得到消息量。编号仅用于关联，不授予权限。

```math
M=(q+u)+q=2q+u
```

## 综合例题

初始化、列举和查询使 q=3。一次就绪通知得到出站 4 行、入站 3 行，共 7 行。子进程测试增加一次过早列举和一次越权查询，各加两行，共 11 行。若等待通知响应会卡住。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_stdio
python3 -B - <<'PY'
from forge import *
a = Forge()
print(Session("blue").handle(rpc(1,"tools/list")))
a.db.close()
PY
```

Python 3.12 实测

```text
{'jsonrpc': '2.0', 'id': 1, 'error': {'code': -32600, 'message': 'Rejected'}}
```

## 回归测试精读

像测试那样启动 server.py 子进程，每行写一个 JSON 对象。删去就绪通知后，即使参数正确后续调用也会报错。改模式前先检查会话状态。

```python
def test_stdio(self):
    msgs = [rpc(1,"tools/list"), rpc(2,"initialize", protocolVersion=VERSION,
            capabilities={},clientInfo={"name":"test","version":"1"}),
            rpc(None,"notifications/initialized"), rpc(3,"tools/list"),
            rpc(4,"tools/call",name="lookup",arguments={"doc":"d2"}),
            rpc(5,"tools/call",name="lookup",arguments={"doc":"d3"})]
    out = subprocess.check_output([sys.executable,"-B","server.py"], text=True,
                                  input="".join(json.dumps(m)+"\n" for m in msgs), timeout=5)
    rows = list(map(json.loads,out.splitlines()))
    self.assertEqual([r["id"] for r in rows],[1,2,3,4,5])
    self.assertIn("error", rows[0])
    self.assertEqual(rows[2]["result"]["tools"][0]["name"], "lookup")
    self.assertEqual(rows[3]["result"]["content"][0]["text"], "disk alert rotate logs")
    self.assertIn("error",rows[4])
```

## 工程取舍与总结

这个固定版本子集拒绝其他版本，未实现 HTTP、授权协商和取消。发现结果仅在会话内缓存。扩展适配器时区分协议错误与带 isError 的工具结果。

## 独立练习

正常会话不重复发现，再查一次。

## Interview · Model Context Protocol

1. What is a notification?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_stdio`?
4. When can discovery be cached?
5. Why is the client waiting forever?
6. How would you handle concurrent calls?
7. Add a second lookup without rediscovery to the healthy exchange.

[Answers / 参考答案](Answers.CN.md#a06) · [Primary reading / 原始资料](https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle)

[English](A06-Model-Context-Protocol.md) · [简体中文](A06-Model-Context-Protocol.CN.md) · ← [A05-Tool-Calling](A05-Tool-Calling.CN.md) · [目录 / Index](README.CN.md) · [A07-Agent-Architecture](A07-Agent-Architecture.CN.md) →
