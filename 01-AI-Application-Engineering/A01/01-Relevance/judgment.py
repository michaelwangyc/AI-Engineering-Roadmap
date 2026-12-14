"""Constructed examples only. No human annotations or user logs."""
from collections import Counter
from fractions import Fraction
from math import isfinite


def agreement(left, right):
    """Pair by task ID. Undefined kappa is distinct from zero agreement."""
    if not left or left.keys() != right.keys():
        raise ValueError("need identical nonempty task sets")
    n = len(left)
    a, b = Counter(left.values()), Counter(right.values())
    observed = Fraction(sum(left[i] == right[i] for i in left), n)
    expected = Fraction(sum(a[label] * b[label] for label in a), n*n)
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return observed, expected, kappa


def losses(p, wrong, turn, unresolved, reply):
    """Expected costs conditional on a single ambiguous query."""
    if not all(0 <= x <= 1 for x in (p, reply)):
        raise ValueError("invalid probability")
    if any(not isfinite(x) or x < 0 for x in (wrong, turn, unresolved)):
        raise ValueError("invalid cost")
    return {"answer": (1-p)*wrong, "clarify": turn+(1-reply)*unresolved,
            "abstain": unresolved}


if __name__ == "__main__":
    # A = answer, C = clarify, S = abstain. Same seven IDs as cases.json.
    ids = "RMCFLPN"
    print("agreement", *(str(x) for x in agreement(
        dict(zip(ids, "AAAAASS")), dict(zip(ids, "AACAASS")))))
    for p, reply in [(.6, .75), (.9, .75), (.6, .125)]:
        costs = losses(p, 10, 1, 4, reply)
        print(p, reply, {key: round(value, 3) for key, value in costs.items()})
