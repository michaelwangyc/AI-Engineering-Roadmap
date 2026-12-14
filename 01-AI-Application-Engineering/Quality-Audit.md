# Application Engineering · V3.0 verification / 质量报告

[English index and test mapping](README.md) · [中文目录与测试映射](README.CN.md) · [AgentForge](../06-Projects/AgentForge/README.md) · [运行方法](../06-Projects/AgentForge/README.CN.md)

**Scope / 范围** A01–A13, English and Chinese, shared Python implementation, separate solutions. The index maps each lesson to its runnable regression. F01–F04 are prerequisites. The paired experiment imports F04 sign_p directly. 本次验收限离线教学样例，未评估个人学习成绩。

## Measured / 实测

Apple M2 Pro CPU, CPython 3.12.0, SQLite local, Python float, integer counters and four uint8-range grayscale samples. 19 unittest cases passed. No third-party packages. See [tests](../06-Projects/AgentForge/test_forge.py), [fixture](../06-Projects/AgentForge/experiment.py) and [policies](../06-Projects/AgentForge/comparison.py).

| Policy | Tasks | Correct citations / emitted | Verified lookups | Credits / success | P50 / P95 µs per task |
|---|---:|---:|---:|---:|---:|
| Fast | 5/8 | 4/4 | 4 | 1.6 | 14.146 / 18.209 |
| Review | 8/8 | 7/7 | 7 | 4 | 16.834 / 21.208 |
| Adaptive | 8/8 | 7/7 | 7 | 3 | 17.000 / 22.333 |

Ten warmup passes, 100 measured passes over eight cases per policy. perf_counter_ns, median and nearest-rank P95 over 800 calls. Separately timed review batches of eight (10 warmups, 100 samples) measured 128.2295 / 172.417 µs. Timings include local execution and in-process verification, exclude process startup and network. Credits are synthetic. 延迟按单任务与整批分别计时，模拟成本不代表 API 账单。重复计时没有增加独立任务数。

| Lessons | Observation / 实测 | Boundary / 局限 |
|---|---|---|
| A01–02 | Recall@2 and nDCG@2 both 4/7 → 7/7 | Handwritten aliases, no independent holdout / 手写别名，无独立留出集 |
| A03 | 4, 5, 10 slots yield 0, 7, 7 correct answerable cases | Word slots / 词槽近似 |
| A04 | 127 abstains, 128 retrieves d2 | Synthetic raster / 无真实视觉模型 |
| A05–06 | Invalid shapes and forbidden IDs rejected, 5 replies for 6 stdio messages | MCP 2025-06-18 subset / 未做完整互操作认证 |
| A07–08 | Adaptive uses 24 vs 32 credits, cancellation before write leaves zero rows | Fixed router / 无真实 LLM 推理评测 |
| A09–10 | Refresh at 66 expires at 126, write alone denied | Logical TTL, fixed registry / 未验证物理删除 |
| A11 | 3 wins, 0 losses, 5 ties. Two-sided p=0.25 | Related intents / 不支持泛化结论 |
| A12 | 21/21 forbidden rejected, 0/7 false refusals, 7 ticket rows | Synthetic principals / 非生产认证 |
| A13 | One attempt before/after timeout gives unknown with 0/1 rows. Two attempts recover both with one row each. Persistent outage stays unknown with zero rows | Local deduplication / 不保证外部恰好一次 |

## Release boundary / 发布边界

The delayed reply case can leave a committed ticket even on an unknown result. Reconcile before retrying. The lexical baseline misses flush, storage and purge. A nonempty wrong answer can still defeat adaptive fallback. Production evaluation needs independent intent groups, authenticated tools, a real model and calibrated costs, concurrent failure tests and explicit retention rules. 本地实验不覆盖真实模型、第三方框架对照、完整 MCP 兼容性、并发生产负载或云服务。下一阶段前应按目标场景另行冻结数据、权限、模型和预算。

## Publication checks / 发布核验

[Lesson and code revision](https://github.com/michaelwangyc/AI-Engineering-Roadmap/commit/5272106253cd2cbb546e95be8fe8c5d9d12e611a) · 26/26 GitHub lesson pages rendered the expected display formula as MathML in headless Chrome without renderer errors. All 13 pairs had identical fenced blocks. Local checks resolved 483 relative links across 33 Markdown files, replayed each example and checked numerical results. 公式显示检查与数值复算分开执行。未逐项验证外部参考资料的可用性。后续提交补充本记录及双语概念题解答，教材与实验代码不变。
