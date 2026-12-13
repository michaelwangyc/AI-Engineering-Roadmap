"""Explicit educational models. These functions do not simulate accelerator timing."""
import numpy as np


def ring_sum(shards):
    """Equal-size chunks. Each rank first owns one reduced chunk, then gathers all."""
    p = len(shards)
    buffers = [list(np.split(np.asarray(row).copy(), p)) for row in shards]
    for step in range(p-1):
        sends = [buffers[r][(r-step)%p].copy() for r in range(p)]
        for r, chunk in enumerate(sends):
            buffers[(r+1)%p][(r-step)%p] += chunk
    for step in range(p-1):
        sends = [buffers[r][(r+1-step)%p].copy() for r in range(p)]
        for r, chunk in enumerate(sends):
            buffers[(r+1)%p][(r+1-step)%p] = chunk
    return np.stack([np.concatenate(chunks) for chunks in buffers])


def stage_times(times, microbatches):
    """Forward-only serial stages with unlimited buffers and no link costs."""
    available = [0.] * len(times)
    for _ in range(microbatches):
        previous = 0.
        for index, duration in enumerate(times):
            previous = max(available[index], previous) + duration
            available[index] = previous
    return available


def quantize_rows(x):
    """Symmetric per-row int8 weight-only reference, scale 1 for zero rows."""
    magnitude = np.max(np.abs(x), axis=1, keepdims=True)
    scales = np.where(magnitude == 0, 1., magnitude/127)
    return np.clip(np.rint(x/scales), -127, 127).astype(np.int8), scales


if __name__ == "__main__":
    inputs = np.arange(16).reshape(4,4)
    reduced = ring_sum(inputs)
    np.testing.assert_array_equal(reduced, np.broadcast_to(inputs.sum(axis=0),reduced.shape))
    print("ring output, all four ranks:", reduced[0])
    print("four microbatches; stage finish times (model units):",stage_times([2,3,1],4))
    x = np.array([[0.,0.,0.],[-2.,.3,2.]])
    q,s = quantize_rows(x)
    print("per-row int8 reconstruction max abs:", np.abs(q*s-x).max())
