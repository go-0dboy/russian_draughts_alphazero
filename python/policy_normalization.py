"""Normalize each exact legal-action list independently in FP32.

The reference is the original per-position CPU softmax loop. The
segmented implementation avoids one Python iteration per position.
Both operate in-place on the flat logits after D2H.
"""
import numpy as np


def normalize_scalar(policy, counts):
    start = 0
    for count in counts:
        if count:
            p = policy[start:start+count]
            p[:] = np.exp(p - p.max())
            p[:] /= p.sum()
        start += count
    return policy


def normalize_segmented(policy, counts):
    if policy.size == 0:
        return policy
    # Positions without board moves have an empty policy range. Dropping
    # their zero lengths preserves the order/offset of every actual move.
    nonempty = counts[counts > 0]
    starts = np.cumsum(nonempty, dtype=np.int64) - nonempty
    maxima = np.maximum.reduceat(policy, starts)
    np.subtract(policy, np.repeat(maxima, nonempty), out=policy)
    np.exp(policy, out=policy)
    sums = np.add.reduceat(policy, starts)
    np.divide(policy, np.repeat(sums, nonempty), out=policy)
    return policy


NORMALIZERS = {"scalar": normalize_scalar, "segmented": normalize_segmented}
