# 05 · 虚拟内存与分页

[English](05-Virtual-Memory-and-Paging.md) · [简体中文](05-Virtual-Memory-and-Paging.CN.md) · [目录](README.CN.md) · [← 缓存与内存访问](04-Cache-and-Memory-Access.CN.md) · [操作系统 →](06-Operating-Systems.CN.md)

## 问题与先修

虚拟内存（virtual memory）把进程地址与物理页框分开。地址翻译将地址拆成页号和不变的页内偏移。快表（TLB）缓存映射；TLB 未命中可以在无磁盘 I/O 时解决。

先修阅读 · [缓存与内存访问](04-Cache-and-Memory-Access.CN.md)

**学习目标。** 完成推导与对照实验后，能独立回答：64 项 TLB 映射 4 KiB 页。理想覆盖范围多大，为何低于该范围仍会未命中？

## 推导与手算实例

欧几里得除法唯一确定字节所在页及偏移。翻译替换页框号而保留页内偏移。页表遍历读取映射数据，缺页异常则交给操作系统处理。按需零页分配和保护异常说明异常不必触发磁盘读取。

页大小 4096 字节时，虚拟地址 8205 的页号为 2、偏移 13。若映射到页框 7，物理地址为 28685。映射还须允许相应访问权限。

```math
a=pS+o,\quad 0\le o<S
```

```math
8205=2(4096)+13,\qquad 7(4096)+13=28685
```

## 实现与验证

用 Python 复现手算过程，执行最后一行前先预测结果。共享模块包含本实现。 [cpu_lab.py](cpu_lab.py)

```python

def translate(address,page_size,frames):
    page,offset=divmod(address,page_size)
    return frames[page]*page_size+offset

print(translate(8205,4096,{2:7}))
```

## 对照实验与工程含义

翻译一页的最后一个字节。偏移为 4095；虚拟地址加一就需要新映射。相邻虚页的物理页框可以不相邻。

```python
print(translate(8191,4096,{1:4}))
```

在本章目录执行两项回归检查，并与[实测输出](Results.md)中的两个条件对比。

```bash
python3 -m unittest test_examples.WorkedExamples.test_translate_baseline test_examples.WorkedExamples.test_translate_intervention
```

## 英文面试与独立检查

**独立练习。** 64 项 TLB 映射 4 KiB 页。理想覆盖范围多大，为何低于该范围仍会未命中？

What does a larger page buy and cost?

大页的收益与代价是什么？

[参考答案与工程取舍](Interview-Answers.CN.md#lesson-05)

[一手资料](https://docs.kernel.org/mm/page_tables.html)
