# AI Infrastructure Engineering

[English](README.md) · [简体中文](README.CN.md) · [Roadmap](../ROADMAP.md)

**[Course design](Course.md) · [I01.03 worked lesson](studio/Lesson.md)**

51 lessons planned, one worked lesson available. The following readings, labs and audit cover the earlier edition.

## Background reading

Start from the F03 CPU and memory measurements. Follow one workload from arithmetic intensity and GPU execution to compilation, request scheduling, collectives, training, distributed inference and capacity decisions. Each chapter links its executable evidence and an independent interview answer.

1. [Computer Systems for AI](I01-Computer-Systems-for-AI.md)
2. [GPU Architecture and Accelerated Computing](I02-GPU-Architecture-and-Accelerated-Computing.md)
3. [CUDA and GPU Programming](I03-CUDA-and-GPU-Programming.md)
4. [PyTorch Internals and AI Compiler](I04-PyTorch-Internals-and-AI-Compiler.md)
5. [LLM Inference Engine](I05-LLM-Inference-Engine.md)
6. [Distributed Computing for AI](I06-Distributed-Computing-for-AI.md)
7. [Distributed Training Infrastructure](I07-Distributed-Training-Infrastructure.md)
8. [Distributed Inference Infrastructure](I08-Distributed-Inference-Infrastructure.md)
9. [AI Infrastructure Performance Engineering](I09-AI-Infrastructure-Performance-Engineering.md)
10. [Capstone and Interview Mastery](I10-Capstone-and-Interview-Mastery.md)

## Reproduce the CPU labs

Run from the repository root. The tested setup used Python 3.12, PyTorch 2.15.0 CPU and NumPy 2.2.6. The Gloo exercise starts two processes on the same host and needs local socket access. For the tested dependency versions install numpy==2.2.6 and torch==2.15.0. GPU-specific build and run commands are in GPU Kernel Lab.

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

[MiniVLLM](../06-Projects/MiniVLLM/README.md) · [GPU Kernel Lab](../06-Projects/GPU-Kernel-Lab/README.md) · [Quality audit / 实测与验收](Quality-Audit.md)
