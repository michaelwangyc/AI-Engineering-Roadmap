# A06 · Model Context Protocol

[English](A06-Model-Context-Protocol.md) · [简体中文](A06-Model-Context-Protocol.CN.md) · ← [A05-Tool-Calling](A05-Tool-Calling.md) · [目录 / Index](README.md) · [A07-Agent-Architecture](A07-Agent-Architecture.md) →

## Overview and motivation

A client discovers tools before the server is ready. Model Context Protocol (MCP) gives the host and a tool server an explicit session lifecycle.

**Prerequisite** · [10-Networking-TCP-and-RPC](../00-Foundations/03-Computer-Systems/10-Networking-TCP-and-RPC.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_stdio` and defend a change to the design.

## Mechanism

Use one client per server connection. Send initialize with protocol version, capabilities and client identity. Check the negotiated version and tools capability, then send notifications/initialized without an ID. Discover inputSchema via tools/list. Bind tools/call to that session and correlate responses by ID. Keep diagnostics off stdout on stdio.

## Derivation

In a serial exchange, let q count requests and u count one-way notifications. Every completed request has one reply. Counting outbound and inbound JSON lines gives the wire volume in messages. IDs count correlations, not authorization grants.

```math
M=(q+u)+q=2q+u
```

## Worked example

Initialize, list and lookup give q=3. One ready notification gives 4 outbound lines and 3 inbound, 7 total. The subprocess test adds a premature list and a forbidden lookup. Each adds two lines, bringing the total to 11. Reading a reply for the notification would stall.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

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

Observed on Python 3.12

```text
{'jsonrpc': '2.0', 'id': 1, 'error': {'code': -32600, 'message': 'Rejected'}}
```

## Reading the regression test

Run server.py as a subprocess as in the test. Write a single JSON object per line. If the ready notification is removed, later calls return errors even with correct arguments. Check session state before changing the schema.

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

## Engineering trade-offs and summary

This fixed-version subset rejects unsupported versions and lacks HTTP, authorization negotiation and cancellation. Cache discovery per session only. Separate protocol errors from a tool result marked isError when extending the adapter.

## Independent exercise

Add a second lookup without rediscovery to the healthy exchange.

## Interview · Model Context Protocol

1. What is a notification?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_stdio`?
4. When can discovery be cached?
5. Why is the client waiting forever?
6. How would you handle concurrent calls?
7. Add a second lookup without rediscovery to the healthy exchange.

[Answers / 参考答案](Answers.md#a06) · [Primary reading / 原始资料](https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle)

[English](A06-Model-Context-Protocol.md) · [简体中文](A06-Model-Context-Protocol.CN.md) · ← [A05-Tool-Calling](A05-Tool-Calling.md) · [目录 / Index](README.md) · [A07-Agent-Architecture](A07-Agent-Architecture.md) →
