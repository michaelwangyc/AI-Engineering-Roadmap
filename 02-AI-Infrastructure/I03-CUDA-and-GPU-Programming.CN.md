# I03 · CUDA 与 GPU 编程

[English](I03-CUDA-and-GPU-Programming.md) · [简体中文](I03-CUDA-and-GPU-Programming.CN.md) · [目录](README.CN.md) · [← I02](I02-GPU-Architecture-and-Accelerated-Computing.CN.md) · [I04 →](I04-PyTorch-Internals-and-AI-Compiler.CN.md)

## 概览与学习目标

为任意正 M、K、N 实现两种 CUDA C++ 矩阵内核，并解释各同步点。先用 CPU 分块参考验证边缘行为，项目另提供支持 CUDA 的主机可执行的对比程序。

先修阅读 · [08-Concurrency-and-Synchronization](../00-Foundations/03-Computer-Systems/08-Concurrency-and-Synchronization.CN.md)

## 原理与数据流

朴素内核中每个网格线程块负责 C 的一个矩形，线程 (x,y) 计算一个行列点积。分块内核协同将 A、B 各一块装入共享内存，每条线程参与加载。第一道块屏障保证内积前数据可见，第二道防止较快 warp 覆盖仍被读取的块。若在屏障前分歧返回，可能使其余线程等待。

## 推导与手算

```math
C_{ij}=\sum_{u=0}^{\lceil K/T\rceil-1}\sum_{v=0}^{T-1}A_{i,uT+v}B_{uT+v,j}
```

令 M=67、K=35、N=53、T=16，网格沿行五块、沿列四块。K 有三块，最后仅 A 的三列和 B 的三行有效；对应行列其余十三项补零。仅有效输出位置写回。每个完整 K 块加载 2T² 个 FP32 值后执行 2T³ FLOP，不计输出流量时为每输入字节 T/4 FLOP。

## 代码实践

对照 CPU 三重分块循环与 gemm.cu 的 blockIdx 和 K 循环。CPU 切片在边界缩短，CUDA 仍执行整块但屏蔽无效加载，两者实现相同的补零求和。先复现奇数维 CPU 基线；CUDA 上用程序的朴素和分块两版，并在不同输入规模复测后比较速度。

[CUDA GEMM](../06-Projects/GPU-Kernel-Lab/gemm.cu) · [CPU oracle](../06-Projects/GPU-Kernel-Lab/reference.py)

按目录说明配置环境后，在 Infra 目录运行

```bash
python -m unittest -v test_infra.InfraTests.test_irregular_tiles
```

## 工程权衡与排错

归约（reduction）同样先合并局部结果，再按所需范围同步。合并访存关注每条指令的跨通道地址。共享内存银行冲突和寄存器压力可抵消理论复用增益。CUDA 流对提交工作排序；独立流只有在依赖与资源允许时才能重叠。用被测流上的事件并等待完成。Nsight Systems 可定位主机间隙，Nsight Compute 可检验寄存器、占用率及内存假设。源码将预热后的内核计时与传输分开。

## 从块归约到流

对二次幂归约，先由各线程将一个输入或加法单位元写入共享内存。屏障后，下半线程加上上半对应项，再由全部线程到达屏障。反复将活跃范围减半，直至第零线程获得块和。第二次启动归约块和，或以受控原子操作合并。线程块屏障不能实现全网格依赖。若复制与计算流水化，应双缓冲输入区，在消费者完成后记录事件，再允许生产者复用。重叠需要合适的复制引擎、内存类型及独立缓冲。

```math
W=128+64+32+16+8+4+2+1=255,\qquad D=\log_2 256=8
```

## 独立练习与英文面试

T=16 时两个 FP32 块需多少共享存储？32 宽块是否总更好？

Change K to 1 and then 33. Which loads must become zero and why can a correct tiled kernel still lose to the naive version?

把 K 改为 1 再改为 33，哪些加载应补零？为何正确的分块内核仍可能慢于朴素版本？

[独立参考答案](Interview-Answers.CN.md#i03) · [实验记录](Quality-Audit.md)

## 一手资料

[原始资料](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
