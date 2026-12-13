"""Paired bootstrap of group-level success differences on a fixed synthetic workload."""
import random
import statistics
from cpu_lab import paired_delta, transitions


def main():
    groups = [(1, 1), (1, 0), (0, 1), (0, 1), (1, 1)] * 8
    before, after = zip(*groups)
    observed = paired_delta(before, after)
    rng = random.Random(17)
    estimates = []
    for _ in range(5000):
        pairs = rng.choices(groups, k=len(groups))
        estimates.append(paired_delta(*zip(*pairs)))
    lower, *_, upper = statistics.quantiles(estimates, n=40, method="inclusive")
    print(f"groups={len(groups)}, fixes/losses={transitions(before, after)}, delta={observed:.3f}")
    print(f"5000 paired resamples, seed 17, percentile interval=[{lower:.3f}, {upper:.3f}]")


if __name__ == "__main__":
    main()
