# GPU Kernel Lab · GPU 算子实验

[English](README.md) · [I03](../../02-AI-Infrastructure/I03-CUDA-and-GPU-Programming.CN.md) · [I04](../../02-AI-Infrastructure/I04-PyTorch-Internals-and-AI-Compiler.CN.md)

## 阶段一 · CPU 基线

在 Infra 目录执行 `python -m unittest -v test_infra.InfraTests.test_irregular_tiles test_infra.InfraTests.test_reductions`。NumPy 分块基线与线程块 GEMM 使用相同的 K 分区，Torch 独立核对稳定 softmax 及带权 RMSNorm。不规则矩阵 (67,35) × (35,53) 已以 FP32、种子 17 实际运行。[实测结果与验证边界](../../02-AI-Infrastructure/Quality-Audit.md)

## 阶段二 · CUDA C++ GEMM

在配有 NVIDIA GPU 的 CUDA 开发主机上，于本目录运行以下命令。为其他主机构建时选择设备及工具链支持的目标架构。

```bash
nvcc -O3 -arch=native gemm.cu -o gemm
./gemm
compute-sanitizer --tool synccheck ./gemm
ncu --set basic ./gemm
```

[gemm.cu](gemm.cu) 包含朴素全局内存内核、共享内存分块版本、主机端基线、错误检查与 CUDA 事件计时。两者输入、形状及 FP32 累积一致。每版预热一次，测 100 次启动，传输和初始化在计时窗口外。记录驱动、GPU、时钟、编译参数与执行顺序，再改变形状与分块大小检验差异。

## 阶段三 · Triton 归约

在具有兼容 CUDA PyTorch 和 Triton 的环境中运行 `python triton_rows.py`。每个程序处理一个连续行，使用 FP32 中间量并屏蔽无效通道。宽度 1、17、1024、1025 覆盖单元素与不规则尾部。先与 PyTorch 核对再剖析。若扩展到任意视图，应传入步幅并添加非连续张量一致性测试。

## 失败分析

只检查输出边界不能保护最后一个 K 块越界的输入加载。反之，若让无效输出线程过早返回，会破坏线程块同步。更改后应分别检验数值与同步。softmax 在指数前补零会改变归一化质量；RMSNorm 的分母应是真实宽度。CPU 基线已执行，CUDA 编译、设备执行、Triton 一致性及 GPU 计时属于硬件阶段。

[一键硬件验收与 Apple GPU 实测](../../02-AI-Infrastructure/hardware/README.md)
