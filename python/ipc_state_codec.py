"""Lossless AZG2 input expansion; independent of PyTorch and model weights."""
import numpy as np

DENSE_STATE_BYTES = 41 * 64 * 4
COMPACT_STATE_BYTES = 160
PLAYABLE = np.array([8*(sq//4)+2*(sq%4)+(sq//4)%2 for sq in range(32)])
SHIFTS = np.arange(32, dtype=np.uint32)


def expand_compact(words):
    """Expand little-endian [N,40] words to exact canonical FP32 NCHW."""
    if words.ndim != 2 or words.shape[1] != 40 or words.dtype != np.dtype("<u4"):
        raise ValueError("invalid compact state array")
    n = len(words)
    states = np.zeros((n, 41, 64), dtype=np.float32)
    states[:, :32, PLAYABLE] = (words[:, :32, None] >> SHIFTS) & np.uint32(1)
    states[:, 32, PLAYABLE] = 1.0
    states[:, 33:, :] = words[:, 32:].view("<f4")[:, :, None]
    return states.reshape(n, 41, 8, 8)
