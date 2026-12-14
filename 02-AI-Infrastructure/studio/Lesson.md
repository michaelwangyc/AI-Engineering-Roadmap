# I01.03 · When does batching help?

[English](Lesson.md) · [简体中文](Lesson.CN.md) · [Course](../Course.md) · [Index](../README.md)

A serving engineer proposes waiting for 16 requests before every projection. A teammate objects that each customer needs only one row. Both can be right. In this 100-minute lab you will decide which clock to optimize, derive a testable performance bound and challenge it with a CPU measurement.

## 1 · Predict before measuring (10 min)

Read [F03 §15](../../00-Foundations/03-Computer-Systems/15-Arithmetic-Intensity-and-Roofline.md). Draw a timeline with arrival, dispatch and completion. Circle the interval seen by the first arrival. Then divide the dispatch-to-completion interval by batch size. Which quantity includes time spent waiting for peers? Write a prediction for both before reading further.

## 2 · Put the memory boundary on paper (20 min)

During decode, take one hidden vector from each of B active sequences. Stack them into X with B rows and d columns. Multiplication by the shared d by d matrix W returns Y with B rows and d columns. Each output is a dot product of length d. Counting one multiply-add as two floating-point operations gives the conventional work estimate F. The exact count with d−1 additions per dot product is slightly smaller.

Pick a boundary between a slower store and fast local storage. Assume X and W start on the slow side, Y is written there once, and no old Y is read. Each element occupies s bytes. Read Bd input elements, read d² weights once across the batch and write Bd outputs. This is idealized compulsory traffic Q. Count every extra crossing if the weights do not stay available to all rows.
```math
F=2Bd^2,\qquad Q=s(d^2+2Bd),\qquad I=\frac{F}{Q}=\frac{2Bd}{s(d+2B)}
```

Arithmetic intensity I has units FLOP/byte. If B is much smaller than d, the denominator barely changes when B doubles. At large B the input and output traffic dominate and I approaches d/s. A batch cannot amortize the output of one request over another.

## 3 · Derive the crossover (20 min)

Use a hypothetical processor with peak P=100 GFLOP/s and bandwidth H=20 GB/s in decimal units. Compute takes at least F/P seconds and movement at least Q/H seconds after unit conversion. Even perfect overlap must wait for the slower activity. Dividing work by this maximum gives the smaller rate. Set the two rates equal to find the ridge R=P/H=5 FLOP/byte.
```math
T\ge\max(F/P,Q/H),\qquad F/T\le\min(P,HI)
```

```math
2Bd\ge Rs(d+2B)\quad\Longrightarrow\quad B\ge\frac{Rsd}{2(d-Rs)}\quad(d>Rs)
```

With d=1024 and FP32 s=4, the threshold is 20480/2008≈10.20. Round up to 11. At B=1, F=2,097,152 and Q=4,202,496 bytes give 0.499 FLOP/byte. At B=16, F=33,554,432 and Q=4,325,376 bytes give 7.76 FLOP/byte. The ceilings are 9.98 and 100 GFLOP/s. If d≤Rs no finite batch reaches the ridge. Explain why before running the experiment.

## 4 · Break the assumption (25 min)

Start with a blank function that accepts B and d. Implement the byte count twice, once sharing weights and once reading them per row. Test B=1 before importing [the reference](batching.py). Change only reuse. When Q becomes sB(d²+2d), B cancels in the ratio. The script reuses F03 roofline and prints both predictions. The optional measurement uses the [Infra environment](../README.md).
```bash
cd 02-AI-Infrastructure/studio
python3 -B -m unittest -v
python3 -B batching.py
python3 -B batching.py --bench
```

Read [the four tests](test_batching.py). Why check both 10 and 11? A wrong rounding rule can pass tests at 1 and 64. For the benchmark, keep the same weight matrix, preallocate the result and compare against a double-precision reference before timing. Repeated use can warm caches. A streaming memory experiment needs a working set larger than the relevant cache and independent traffic measurements.

## 5 · Defend a service decision (25 min)

Apple M2 Pro CPU, PyTorch 2.15.0, one requested PyTorch thread, FP32, seed 7, 1024-square W. Five warmups and 30 timed calls per batch, median perf_counter_ns. The first column counts rows and the last divides the batch median by that count.

| B | Batch µs | µs / row |
|---:|---:|---:|
| 1 | 13.041 | 13.041 |
| 8 | 31.083 | 3.885 |
| 16 | 34.729 | 2.171 |
| 64 | 110.604 | 1.728 |

The first customer cannot leave after 2.171 µs. All 16 results become available after the batch completes. If the earliest request waits 20 µs to form the batch, a representative 34.729 µs call finishes 54.729 µs after arrival. It misses a 50 µs target before counting any other layer. This illustrative sum does not estimate a tail percentile.

Submit a timeline, two traffic models and a test that fails if weight traffic is counted twice. For MiniVLLM inspect [engine.py](../../06-Projects/MiniVLLM/engine.py) and mark where variable sequence lengths complicate the projection-only model. Next, I02 asks whether the lanes actually fetch the bytes your model predicts.

**Defense** · Why does a measured rate above 100 GFLOP/s leave the derivation intact? What would falsify the model on a specific device? Derive the first batch reaching the ridge for two-byte storage while holding both ceilings fixed.

[Defense solutions](Solutions.md)
