"""Independent arithmetic checks for the worked examples. Run with NumPy."""
from collections import Counter
import numpy as np
from numpy.testing import assert_allclose as equal


def probabilities(scores):
    weights = np.exp(scores - np.max(scores))
    return weights / sum(weights)


def main():
    # 01–03: two-step continuation, adjacent pair counts and embedding objective.
    equal(-np.log([3/8, 3/7]).mean(), .914064, atol=1e-6)
    pairs = Counter(pair for text in ["abab"] * 2 for pair in zip(text, text[1:]))
    assert sorted(pairs.values()) == [2, 4]
    equal(np.logaddexp(0, [-2, -1]).sum(), .440190, atol=1e-6)
    equal(np.dot([1, 0], [2, 1]) / np.linalg.norm([2, 1]), .8944, atol=.00005)
    # 04: propagate the gradient through a single active ReLU channel.
    x = np.array([2., -1.])
    up = np.eye(2)
    bias = np.array([-1., 0.])
    down = np.array([3., 2.])
    z = x @ up + bias
    h = np.maximum(z, 0)
    delta = h @ down - 1
    dz = delta * down * (z > 0)
    pred = np.maximum(x @ (up - .01*np.outer(x, dz)) + bias - .01*dz, 0) @ (down - .01*delta*h)
    equal((pred-1)**2/2, .41150592)
    # 05–08: attention, split heads, gated block and rotary features.
    equal(probabilities(np.array([0, 1/np.sqrt(2)])) @ np.diag([2, 4]), [.660477, 2.679046], atol=1e-6)
    equal(4*probabilities(np.array([0, 1]))[1], 2.924234, atol=1e-6)
    x = np.array([3., 4.])
    u = x / np.sqrt(np.mean(x**2))
    equal(x + u + u*u/(1 + np.exp(-u)), [4.352714, 6.099168], atol=1e-6)
    equal([np.cos(1), np.sin(1), np.cos(.01), np.sin(.01)],
          [.540302, .841471, .999950, .010000], atol=1e-6)
    # 09–11: count the actual projection matrices, score logits and preferences.
    d = 4096
    block = 2*d*d + 2*d*8*128 + 3*d*11008 + 2*d
    assert 32000*d + 32*block + d == 5802037248
    equal(-np.log(probabilities(np.array([1000, 1000, 999]))[-1]), 1.861995, atol=1e-6)
    equal(np.exp(-np.log([.5, .25, .8]).mean()), 2.154435, atol=1e-6)
    equal(np.logaddexp(0, -.5), .474077, atol=1e-6)
    # 12–14: decode scores, replay work and interview capacity budget.
    equal(probabilities(np.arange(1, 4)) @ [10, 20, 30], 25.752104, atol=1e-6)
    assert sum(range(33, 97), 32) == 4160
    assert 2*32*4096*8*128*2 == 512 * 2**20
    assert 24 * 2**30 // (512 * 2**20) == 48
    # Cross-check secondary examples separately from the primary lab.
    equal(1/np.sqrt((3/8)*(3/7)), np.sqrt(56)/3)
    assert 256+100 == 356 and 8192-512 == 7680
    equal(.3*.2, .06)
    equal(.1*.4, .04)
    table = np.array([[1, 2], [-1, 3], [0, 4]])
    equal(np.eye(3)[[2, 0, 2]] @ table, [[0, 4], [1, 2], [0, 4]])
    equal(np.array([.2, .4]) - .1*np.array([-.8, .4]), [.28, .36])
    assert 50000*768*2 == 76800000
    assert 2*768*3072 == 4718592
    equal(np.outer(np.array([2, -1]), [6, 0]), [[12, 0], [-6, 0]])
    equal(probabilities(np.array([0, 1/np.sqrt(2)])), [.330238, .669762], atol=1e-6)
    assert 2*32**2 + 2*32*2*8 == 3072
    for heads, mib in [(32, 2048), (8, 512), (1, 64)]:
        assert 2*32*4096*heads*128*2 == mib*2**20
    equal((x-x.mean())/x.std(), [-1, 1])
    equal(u, [.848528, 1.131371], atol=1e-6)
    equal(u*u/(1+np.exp(-u)), [.504186, .967797], atol=1e-6)
    equal([np.sin(1), np.cos(1), np.sin(.01), np.cos(.01)],
          [.841471, .540302, .010000, .999950], atol=1e-6)
    equal([np.cos(np.pi/2), np.cos(np.pi)], [0, -1], atol=1e-14)
    equal(probabilities(np.array([2, 1])) @ np.diag([2, 4]), [1.462118, 1.075766], atol=1e-6)
    assert 2*32000*d + 32*block + d == 5933109248
    equal(probabilities(np.array([2, 1, 0])/.5), [.8668, .1173, .0159], atol=5e-5)
    equal(probabilities(np.array([2, 1, 0])/2), [.5065, .3072, .1863], atol=5e-5)
    equal((np.arange(3)-1)/np.std(np.arange(3)), [-1.224745, 0, 1.224745], atol=1e-6)
    assert 8*(4096+4096) == 65536
    equal(100*65536/4096**2, .390625)
    equal(np.diff([120, 145, 180]), [25, 35])
    equal((180-120)/2, 30)
    assert 2*2*96*2*8*4 == 24576
    equal(-np.log([.25, .5]).mean(), 1.039721, atol=1e-6)
    equal(np.diff([100, 125, 155, 190]), [25, 30, 35])
    equal((190-100)/3, 30)
    print("Worked-example checks passed for lessons 01–14.")


if __name__ == "__main__":
    main()
