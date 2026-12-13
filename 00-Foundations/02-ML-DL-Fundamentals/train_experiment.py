"""Fit a one-feature linear model and test the analytic solution and stability."""
import numpy as np


def fit(x, y, rate, steps):
    design = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(2)
    for _ in range(steps):
        residual = design @ w - y
        w -= rate * (design.T @ residual) / len(y)
    return w


def main():
    rng = np.random.default_rng(17)
    x = rng.uniform(-1, 1, 256)
    y = 1 + 2*x + rng.normal(0, .1, len(x))
    # Hold out the last 64 observations before fitting or choosing a reference.
    design = np.column_stack([np.ones(len(x)), x])
    oracle = np.linalg.lstsq(design[:192], y[:192], rcond=None)[0]
    for rate in (.1, 3.0):
        w = fit(x[:192], y[:192], rate, 400)
        loss = np.mean((design[192:] @ w - y[192:])**2)
        print(f"rate={rate}, validation MSE={loss:.8g}, norm={np.linalg.norm(w):.8g}")
        if rate == .1:
            np.testing.assert_allclose(w, oracle, atol=1e-5)
    print("Stable fit matches training-only least-squares reference.")


if __name__ == "__main__":
    main()
