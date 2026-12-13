"""Measure a real CPU workload and check identical results under two traversal orders."""
import platform
import statistics
import sys
import time

import numpy as np


def run():
    size = 2048
    x = np.arange(size * size, dtype=np.float64).reshape(size, size)
    print(platform.machine(), platform.system(), platform.release(), sys.version.split()[0], np.__version__)
    print("2048 x 2048 float64, 2 warm-ups per order, 11 measured pairs, wall-clock ms")
    times = {"rows": [], "columns": []}
    expected = (size * size - 1) * size * size / 2
    for trial in range(13):
        for name in (("rows", "columns") if trial % 2 == 0 else ("columns", "rows")):
            view = x if name == "rows" else x.T
            start = time.perf_counter_ns()
            total = sum(float(line.sum()) for line in view)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if total != expected:
                raise ArithmeticError("Traversal changed the sum")
            if trial >= 2:
                times[name].append(elapsed)
    for name, samples in times.items():
        print(name, "median ms", round(statistics.median(samples), 3),
              "range ms", round(min(samples), 3), round(max(samples), 3))


if __name__ == "__main__":
    run()
