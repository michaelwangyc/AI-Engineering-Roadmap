# AI 基础设施工程

[English](README.md) · [简体中文](README.CN.md) · [Roadmap](../ROADMAP.CN.md)

**[课程设计](Course.CN.md) · [I01.03 样课](studio/Lesson.CN.md)**

共规划 51 节课，目前一节样课可运行。以下为原有背景阅读与实验，原质量报告仅覆盖该版本。

## 背景阅读

从 F03 的 CPU 与内存实测出发，沿同一工作负载学习算术强度、GPU 执行、编译、请求调度、集合通信、训练、分布式推理及容量决策。每章均链接可执行证据与独立面试答案。

1. [面向 AI 的计算机系统](I01-Computer-Systems-for-AI.CN.md)
2. [GPU 架构与加速计算](I02-GPU-Architecture-and-Accelerated-Computing.CN.md)
3. [CUDA 与 GPU 编程](I03-CUDA-and-GPU-Programming.CN.md)
4. [PyTorch 内部机制与 AI 编译器](I04-PyTorch-Internals-and-AI-Compiler.CN.md)
5. [大语言模型推理引擎](I05-LLM-Inference-Engine.CN.md)
6. [AI 分布式计算](I06-Distributed-Computing-for-AI.CN.md)
7. [分布式训练基础设施](I07-Distributed-Training-Infrastructure.CN.md)
8. [分布式推理基础设施](I08-Distributed-Inference-Infrastructure.CN.md)
9. [AI 基础设施性能工程](I09-AI-Infrastructure-Performance-Engineering.CN.md)
10. [综合项目与技术答辩](I10-Capstone-and-Interview-Mastery.CN.md)

## 复现 CPU 实验

从仓库根目录开始。已测环境为 Python 3.12、PyTorch 2.15.0 CPU、NumPy 2.2.6。Gloo 实验在同一主机启动两个进程并需要本地套接字。精确复现实测依赖可安装 numpy==2.2.6 和 torch==2.15.0。GPU 专用编译与运行命令见 GPU Kernel Lab。

```bash
cd 02-AI-Infrastructure
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python labs.py
python parallel_models.py
python distributed_lab.py
python performance.py
```

[MiniVLLM](../06-Projects/MiniVLLM/README.CN.md) · [GPU Kernel Lab](../06-Projects/GPU-Kernel-Lab/README.CN.md) · [Quality audit / 实测与验收](Quality-Audit.md)
