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

## Release verification

The 43 F02–F04 lessons on GitHub at curriculum revision `13650957dab6925ac74fffdd24edd158c2899781` were opened in Chrome in both languages. All 86 pages produced their expected display MathML, totaling 172 rendered equations, with no reported math error elements. All 84 runnable Python snippets in the 42 new English lessons executed. Their corresponding Chinese code blocks and equations matched. F02's existing first lesson was included in the parity and rendering checks. The F01 rendering and fragment checks are recorded separately above.

The F02 training experiment matched a training-only NumPy least-squares fit at learning rate 0.1; held-out mean squared error was 0.0075412896. With rate 3.0 the same 400 updates diverged to held-out error 2.2589512e+241. In F04's synthetic paired study, 16 repairs and eight regressions across 40 group observations yielded a 0.200 mean improvement. The 5000-resample percentile interval was [−0.025, 0.425]. This interval illustrates uncertainty under the stated sampling assumptions.

完成 Foundation 后，进入 I01 前可使用 F03 的工作量、带宽与内存层次模型独立分析一次性能测量，并用 F04 的配对实验方法判断变化是否超出样本波动。这里的教材交付记录不包含学习者个人评估。

The publication check resolved 1,381 internal Markdown references under the Foundation directories, including relative targets and fragments. The 68 distinct external primary-reading and documentation URLs were checked by HTTP. Four publisher links were replaced by accessible technical reports, university-hosted papers or official documentation. A timed-out university mirror was replaced by a verified HTTP 200 copy of Gifford's paper. HTTP availability was checked at release time.
