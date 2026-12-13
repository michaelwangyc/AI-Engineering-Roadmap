# MiniVLLM · CPU 推理引擎

[English](README.md) · [I05](../../02-AI-Infrastructure/I05-LLM-Inference-Engine.CN.md) · [I10](../../02-AI-Infrastructure/I10-Capstone-and-Interview-Mastery.CN.md)

## 运行与复现

激活 [Infra 实验环境](../../02-AI-Infrastructure/README.CN.md)，在本目录执行 `python engine.py`。入口固定种子 17，初始化 F01 的小型解码器，打印两个提示的贪心续写。在 Infra 目录运行 `python -m unittest -v test_infra` 验证一致性与失败处理，运行 `python labs.py` 回放不同长度请求，运行 `python performance.py` 进行配对并发对比。

## 请求接口

输入为若干对“非空 token ID 序列、正生成预算”。全部请求同时到达。返回状态保持输入顺序，含生成 ID 与从调度起点计算的发射秒数。传入一个 EOS ID 可让各序列提前结束。CPU 模型采用无填充 token ID 与贪心采样（greedy sampling）。一次调用同步运行，直到返回才结束对调度状态的占用。

```python
import torch
from engine import Engine, TinyLM

torch.manual_seed(17)
model = TinyLM().eval()
engine = Engine(model, pages=24, page_size=4, max_batch=3, chunk=4)
rows = engine.generate([([1, 2, 3], 5), ([3, 1], 2)])
assert [len(row.generated) for row in rows] == [5, 2]
```

本地检查点（checkpoint）须保存含 `architecture`（TinyLM 构造参数）及 `weights`（状态字典）的字典。使用 `Engine.from_checkpoint(path, pages=24)` 加载。已测加载器映射到 CPU，并要求参数名称及形状匹配。

## 源码实践

1. `Pages.reserve` 获取完整物理页，页表将逻辑页号映射到物理槽。按生命周期最大需求预留避免活跃序列在解码中耗尽池，但会浪费容量，也可能让大型待处理请求阻挡短请求。
2. `Engine.generate` 在有槽位及页面时接纳工作，每轮按相同缓存长度和输入块宽分组。提示分块扩充缓存，最后一块产生首个输出 token，随后每步消耗一个已生成 token。
3. `Pages.store` 仅复制新增 KV 位置。`Pages.gather` 为参考注意力算子构造连续批量。该复制与固定页池都是实现成本；原生 GPU 分页注意力内核可直接消费块表。
4. 遇到 EOS、预算结束或异常会归还页面。测试对比多 token 追加后的 logits、对整前缀贪心生成的 token 一致性、检查点恢复，以及发生失败后的空闲页清单。

## 项目答辩

设置页大小二、提示长度三。追踪逻辑位置 0、1、2 对应的物理页，然后在模型返回前注入异常。解释哪些预留页需要归还，以及为何新请求写入相应位置之前无法读取旧载荷。对比两种引擎时要保持权重及前缀一致。

CPU 阶段已实现并测试。原生 GPU 分页注意力、CUDA Graph 回放、在线多租户服务及跨节点恢复属于扩展阶段。本地双进程 KV 交接在[独立通信实验](../../02-AI-Infrastructure/distributed_lab.py)中执行。[实测结果](../../02-AI-Infrastructure/Quality-Audit.md)

[一键硬件验收与 Apple GPU 实测](../../02-AI-Infrastructure/hardware/README.md)
