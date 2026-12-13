# 面试参考答案

## Lesson 01

[计算机体系结构](01-Computer-Architecture.CN.md)

热降频与动态频率会改变主频。应在真实负载下采样计数器，用户延迟还需计入离开 CPU 的时间。

Thermal throttling and dynamic clocks change frequency. Sample counters during the actual workload and include off-CPU intervals for user latency.

**独立练习答案。** 时间乘 1.25/1.2≈1.042，即执行耗时约增加 4.2%。

Time scales by 1.25/1.2≈1.042, so elapsed execution grows by about 4.2%.

## Lesson 02

[CPU 与指令执行](02-CPU-and-Instruction-Execution.CN.md)

超标量核心能在不同单元执行独立指令。即使峰值吞吐高，依赖链仍暴露延迟。

A superscalar core can execute independent instructions on different units. Dependent chains expose latency even if peak throughput is high.

**独立练习答案。** 若停顿阻碍整个流且不可隐藏，十一周期变为十三周期。

If the stall stops progress of the stream and cannot be hidden, eleven becomes thirteen.

## Lesson 03

[存储层次](03-Memory-Hierarchy.CN.md)

多个独立在途请求可以重叠。串行模型更接近依赖加载链，带预取的流式访问则不同。

Independent outstanding requests overlap. This serial latency model describes a dependency chain more closely than a stream with prefetching.

**独立练习答案。** 1+.2(5+.2×80)=5.2 ns。L1 查找只计一次。

1+.2(5+.2×80)=5.2 ns. The L1 hit lookup is paid exactly once.

## Lesson 04

[缓存与内存访问](04-Cache-and-Memory-Access.CN.md)

只有复用工作集和访问顺序适合容量及相联度时才有益。应在相同规模下用计数器验证。

Only if reused working sets and access order suit cache capacity and associativity. Validate with counters and matched problem sizes.

**独立练习答案。** 起始地址 8 至 56 位于第零行，64 开始第一行，共两条冷行。

Start addresses 8 through 56 are in line zero, and address 64 starts line one, giving two cold lines.

## Lesson 05

[虚拟内存与分页](05-Virtual-Memory-and-Paging.CN.md)

每个 TLB 条目的覆盖范围增大，但内部碎片可能浪费空间，也会增加分配难度。

It increases TLB reach per entry but may waste space through internal fragmentation and complicate allocation.

**独立练习答案。** 覆盖 256 KiB。冲突、其他地址空间和访问模式会降低实际覆盖。

Reach is 256 KiB. Conflicts, competing address spaces and the actual page access pattern can reduce effective coverage.

## Lesson 06

[操作系统](06-Operating-Systems.CN.md)

估计可能错误，长作业也可能饥饿。老化和服务等级用部分平均延迟换取公平性。

Estimates can be wrong and long jobs may starve. Aging and service classes trade some mean latency for fairness.

**独立练习答案。** 给定单服务端空闲假设下为零。到达错开时前缀和需计入空闲区间。

Zero under the stated idle single-server assumptions. Prefix sums require correction for idle periods with staggered arrivals.

## Lesson 07

[进程与线程](07-Processes-and-Threads.CN.md)

同一共享驻留页可能被多个进程重复计入。比例分摊会在各映射间分配其占用。

Each process can account for the same shared resident pages. Proportional accounting divides their footprint among mappings.

**独立练习答案。** 假设各写入恰需一私页，新增两页即 8 KiB。元数据及大页可能改变实测占用。

Two new pages add 8 KiB assuming each write needs exactly one private page. Metadata and huge pages may alter observed memory.

## Lesson 08

[并发与同步](08-Concurrency-and-Synchronization.CN.md)

若独立更新可在末尾合并，私有状态能避免争用。还需计入归并成本及顺序要求。

If updates can be combined after independent work, private state avoids contention. Include merge cost and ordering requirements.

**独立练习答案。** A 读后释放，B 读后释放，随后都写一。应保护整个依赖区间。

A reads and releases, B reads and releases, then both write one. The whole dependency must be protected.

## Lesson 09

[异步输入输出](09-Asynchronous-IO.CN.md)

尽可能传播取消，释放并发槽并清理挂起操作。已经发出的外部工作仍可能完成。

Propagate cancellation where supported, release slots and clean up pending operations. Already-issued external work may still finish.

**独立练习答案。** 三批变四批，完成时间从 12 升至 16 ms，变化来自调度边界。

Three waves become four, so completion time jumps from 12 to 16 ms. This is a scheduling boundary, not slower per-item service.

## Lesson 10

[网络、TCP 与 RPC](10-Networking-TCP-and-RPC.CN.md)

提交后响应仍可能丢失。可用持久幂等键，并将结果与副作用原子保存。

A reply can be lost after commit. Use a durable idempotency key and store the operation result atomically with the effect.

**独立练习答案。** 125,000 字节等于一百万比特，传播、协议头和排队前为 1 ms。

125,000 bytes equal one million bits, giving 1 ms before propagation, protocol headers and queueing.

## Lesson 11

[分布式系统基础](11-Distributed-Systems-Fundamentals.CN.md)

相交提供读到更新的机会。版本选择、并发写、故障和读修复还取决于协议。

Intersection provides visibility opportunity. Correct selection of versions, concurrent writes, failures and read repair depend on the protocol.

**独立练习答案。** 若其余四个可达且可确认，最多容忍一个。增大写法定人数用可用性换取交集。

At most one if the remaining four are reachable and can acknowledge. Stronger write quorums trade availability for overlap.

## Lesson 12

[存储系统](12-Storage-Systems.CN.md)

在一致访问顺序下测量有效与设备字节，区分冷热缓存，并计入解压 CPU 成本。

Measure useful and device bytes with matched access order, cold and warm caches, and decompression CPU cost.

**独立练习答案。** 两个 4096 字节读取对应 128 有效字节，优化前为 64 倍。

Two 4096-byte reads for 128 useful bytes gives 64×, before filesystem or device optimizations.

## Lesson 13

[性能测量与剖析](13-Performance-Measurement-and-Profiling.CN.md)

并行工作重叠，嵌套区间也会重复计入包含时间。应查看关键路径和独占时间。

Concurrent work overlaps and nested intervals double-count inclusive time. Examine the critical path and exclusive durations.

**独立练习答案。** 工作量固定时剩余 40% 给出 2.5 倍上限。

The remaining 40% sets a 2.5× ceiling under fixed-work assumptions.

## Lesson 14

[并行计算基础](14-Parallel-Computing-Fundamentals.CN.md)

浮点加法每一步都舍入且不满足结合律。改变树形会改变舍入顺序。

Floating-point addition rounds after each operation and is not associative. Changing tree shape changes rounding history.

**独立练习答案。** 二元加法仍形成三层依赖链，增加工作单元不能缩短跨度。

Binary addition still creates a chain of three dependent levels. Additional workers cannot shorten the span.

## Lesson 15

[算术强度与 Roofline](15-Arithmetic-Intensity-and-Roofline.CN.md)

已加载操作数可跨运算复用从而减少传输。但寄存器压力或另一层局部性不佳可能抵消收益。

It can reuse loaded operands across operations and reduce transferred bytes. Register pressure or poor locality at another level may offset the benefit.

**独立练习答案。** 工作负载和峰值算力都需使用同一计数约定，否则上界与效率单位不一致。

Use the same convention for both the workload and the peak arithmetic rate. Otherwise the ceiling and measured efficiency use inconsistent units.

## Lesson 16

[系统实验与面试](16-Systems-Experiment-and-Interview.CN.md)

核对实际字节、运算量、重叠、排队和峰值假设。若快于下界，说明单位、范围或计数存在矛盾。

Check actual bytes, arithmetic, overlap, queueing and peak assumptions. A result faster than the bound signals inconsistent units, scope or counts.

**独立练习答案。** 固定算术量改变传输字节，再独立改变串行部分。控制预热和并发，对比斜率、截距及实测追踪。

Vary bytes moved at fixed arithmetic and then vary the serial portion independently. Compare slopes and intercepts with measured traces, controlling warm-up and concurrency.
