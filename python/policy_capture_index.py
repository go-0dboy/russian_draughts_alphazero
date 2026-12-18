"""Build compact owner/square indices for exact captured-piece pooling."""
import numpy as np


def capture_index(owners, capmask):
    """Row-major capture indices, offsets including final sentinel.

    owners: int64 position indices [M], capmask: binary [M,32].
    No capture is encoded as an empty bag rather than a dummy square.
    """
    if owners.ndim != 1 or capmask.shape != (len(owners), 32):
        raise ValueError("invalid capture index inputs")
    rows, squares = np.nonzero(capmask)
    indices = owners[rows] * 32 + squares
    offsets = np.empty(len(owners) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.count_nonzero(capmask, axis=1), out=offsets[1:])
    return indices.astype(np.int64, copy=False), offsets
