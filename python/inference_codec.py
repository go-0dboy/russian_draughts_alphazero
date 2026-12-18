"""Packed legal-action decoding shared by replay and the Torch worker.

AZG1 protocol, inputs, output shapes and move order are unchanged.
The scalar decoder is the reference; the vector decoder is an opt-in experiment.
"""
import numpy as np


def decode_move(move: int, current_side: int):
    captures = move & 0xFFFF_FFFF
    to_sq = (move >> 32) & 0x1F
    from_sq = (move >> 37) & 0x1F
    cap_count = (move >> 46) & 0xF
    cap_kings = (move >> 50) & 0xF
    promotes = (move >> 42) & 1
    moving_king = (move >> 43) & 1
    ends_king = (move >> 44) & 1
    is_capture = (move >> 45) & 1
    cfrom = from_sq if current_side == 0 else 31 - from_sq
    cto = to_sq if current_side == 0 else 31 - to_sq
    capmask = np.zeros((32,), dtype=np.float32)
    bits = captures
    while bits:
        lsb = bits & -bits
        sq = lsb.bit_length() - 1
        bits ^= lsb
        capmask[sq if current_side == 0 else 31 - sq] = 1.0
    meta = np.asarray([
        cap_count / 12.0,
        cap_kings / 12.0,
        float(promotes),
        float(moving_king),
        float(ends_king),
        float(is_capture),
        (cfrom // 4) / 7.0,
        (cto // 4) / 7.0,
    ], dtype=np.float32)
    return cfrom, cto, capmask, meta



def decode_moves_scalar(raw, side):
    decoded = [decode_move(int(move), int(s)) for move, s in zip(raw, side)]
    if not decoded:
        return (np.empty(0, np.int64), np.empty(0, np.int64),
                np.empty((0, 32), np.float32), np.empty((0, 8), np.float32))
    return tuple(np.asarray(x) for x in zip(*decoded))


def decode_moves_vector(raw, side):
    """One NumPy operation per feature group, not one Python object per move."""
    raw = np.asarray(raw, dtype=np.uint64)
    side = np.asarray(side, dtype=np.uint8)
    if raw.ndim != 1 or side.shape != raw.shape or np.any(side > 1):
        raise ValueError("invalid packed move batch")
    black = side.astype(bool)
    fr0 = ((raw >> np.uint64(37)) & np.uint64(31)).astype(np.int64)
    to0 = ((raw >> np.uint64(32)) & np.uint64(31)).astype(np.int64)
    fr = np.where(black, 31 - fr0, fr0)
    to = np.where(black, 31 - to0, to0)

    # A rotated position uses square 31-sq. Select the corresponding bit
    # directly from the packed capture mask (the low 32 bits).
    indices = np.arange(32, dtype=np.uint64)
    shifts = np.where(black[:, None], np.uint64(31) - indices, indices)
    mask = ((raw[:, None] >> shifts) & np.uint64(1)).astype(np.float32)
    meta = np.empty((raw.size, 8), dtype=np.float32)
    meta[:, 0] = ((raw >> np.uint64(46)) & np.uint64(15)) / 12.0
    meta[:, 1] = ((raw >> np.uint64(50)) & np.uint64(15)) / 12.0
    for i, shift in enumerate((42, 43, 44, 45), start=2):
        meta[:, i] = (raw >> np.uint64(shift)) & np.uint64(1)
    meta[:, 6] = (fr // 4) / 7.0
    meta[:, 7] = (to // 4) / 7.0
    return fr, to, mask, meta


DECODERS = {"scalar": decode_moves_scalar, "vector": decode_moves_vector}
