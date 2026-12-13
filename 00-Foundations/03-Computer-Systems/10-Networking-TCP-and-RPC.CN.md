# 10 · 网络、TCP 与 RPC

[English](10-Networking-TCP-and-RPC.md) · [简体中文](10-Networking-TCP-and-RPC.CN.md) · [目录](README.CN.md) · [← 异步输入输出](09-Asynchronous-IO.CN.md) · [分布式系统基础 →](11-Distributed-Systems-Fundamentals.CN.md)

## 问题与先修

远程过程调用（RPC）把本地调用变成序列化、传输、远端执行及响应。TCP 提供有序字节流，应用仍需消息分帧和请求标识。响应丢失后重试可能重复执行。

先修阅读 · [异步输入输出](09-Asynchronous-IO.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：1 Gbit/s 链路传输十进制 125 kB 载荷，理想串行化时间是多少？

## 推导与手算实例

对顺序请求与响应，将双向传播时间和全部字节的串行化传输时间相加。若速率单位为比特每秒，须先换为字节每秒。冷 TCP 或 TLS 连接还需握手，多路复用调用可共享建立开销，但仍争用容量。

已建立连接的 RTT 为 2 ms，请求 1000 字节、响应 3000 字节，在 1 MB/s 下传输需 4 ms。处理需 1 ms，排队前总计 7 ms。

```math
T\approx RTT+(b_{req}+b_{resp})/R+t_{service}
```

```math
T=0.002+(1000+3000)/10^6+0.001=0.007\;\mathrm{s}
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def rpc_seconds(rtt,request,reply,rate,service):
    return rtt+(request+reply)/rate+service

print(rpc_seconds(.002,1000,3000,1e6,.001))
```

## 对照实验与工程含义

带宽翻倍，传输时间减半，RTT 和处理成本固定。若小调用主要受 RTT 限制，整体提升比例会更低。

```python
print(rpc_seconds(.002,1000,3000,2e6,.001))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_rpc_seconds_baseline test_examples.WorkedExamples.test_rpc_seconds_intervention
```

## 英文面试与独立检查

**独立练习。** 1 Gbit/s 链路传输十进制 125 kB 载荷，理想串行化时间是多少？

Does TCP guarantee a retried operation runs once?

TCP 能保证重试操作只执行一次吗？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-10)

[一手资料](https://www.rfc-editor.org/rfc/rfc9293)
