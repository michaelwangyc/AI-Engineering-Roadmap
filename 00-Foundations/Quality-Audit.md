# Foundation quality audit · 共同基础质量报告

| Chapter | Materials | Executed evidence |
|---|---|---|
| F01 | [English](01-LLM-Fundamentals/README.md) · [中文](01-LLM-Fundamentals/README.CN.md) | 14 tests, independent arithmetic across lessons 01–14, 39 GitHub fragment targets. [Math rendering and CPU replay](F01-Verification.md) |
| F02 | [English](02-ML-DL-Fundamentals/README.md) · [中文](02-ML-DL-Fundamentals/README.CN.md) | 29 tests, including the existing least-squares lab and a fit/evaluation workflow. [Measured results](02-ML-DL-Fundamentals/Results.md) |
| F03 | [English](03-Computer-Systems/README.md) · [中文](03-Computer-Systems/README.CN.md) | 33 tests. Cache-line counts, useful bytes and time bounds are linked in an integration case. A separate local CPU benchmark compares traversal orders. [Measured results](03-Computer-Systems/Results.md) |
| F04 | [English](04-AI-Evaluation/README.md) · [中文](04-AI-Evaluation/README.CN.md) | 28 tests including a release comparison with identical aggregate scores and divergent task outcomes. [Measured results](04-AI-Evaluation/Results.md) |

The four chapters contain 14, 14, 16 and 13 lesson pairs respectively. In F02–F04 the reader derives the model, predicts a baseline, changes one condition and checks both outcomes. The answer keys include engineering follow-ups and transfer problems. English and Chinese share the same formulas and runnable examples.

## Reproduction

Run each chapter from its own directory. Use Python 3.10+ and NumPy for F02's least-squares lab and F03's hardware experiment. F01 includes its own requirements file. Run unit and workflow tests with `python -m unittest discover -v`. Reproduce F02–F04 with `python experiments.py`. F02 also includes `python linear_algebra.py`. Run F03's measured CPU benchmark using `python profile_cpu.py`. F01's `python check_examples.py` recomputes published examples without importing the teaching model.

## Scope and limitations

The measured F03 traversal used an arm64 CPU and a 2048×2048 float64 array. Row and column medians were 2.232 ms and 15.838 ms over 11 measured pairs after two warm-ups per order. This includes Python loop and NumPy reduction overhead. Cache misses, device bandwidth, GPU throughput, multi-node networking and production latency were not measured. The systems calculations are models under explicit simplifying assumptions. F04 uses controlled synthetic tasks to isolate evaluation choices. The acceptance evidence concerns the teaching materials and executable examples; learner proficiency requires independent assessment.

## 中文复现说明

在各章目录分别运行测试。F01 需要安装本章依赖；F02 最小二乘与 F03 实机遍历需要 NumPy，其余新增参考计算使用 Python 标准库。四章共 104 项测试通过。F03 的真实 CPU 测量包含 Python 循环及 NumPy 归约开销，其余排队、网络和带宽算例均为给定条件下的解析结果。F04 使用合成任务隔离评价方法的影响。教材验证与学习者掌握程度分别评价。
