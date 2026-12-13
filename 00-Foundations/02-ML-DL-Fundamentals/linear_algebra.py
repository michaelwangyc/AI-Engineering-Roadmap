"""Least-squares lab. Run directly with Python and NumPy."""
import numpy as np


def fit(features, targets):
    weights, _, rank, singular = np.linalg.lstsq(features, targets, rcond=None)
    residual = targets - features @ weights
    return weights, residual, rank, singular


if __name__ == "__main__":
    features = np.array([[1., 0.], [1., 1.], [1., 2.]])
    targets = np.array([1., 2., 4.])
    for x in (features, features[:, [0, 0]]):
        w, r, rank, singular = fit(x, targets)
        print("rank", rank, "weights", w, "squared error", r @ r)
        print("normal residual", np.linalg.norm(x.T @ r), "singular values", singular)
