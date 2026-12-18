"""Bitwise dense/compact state parity: synthetic masks and Rust fixture."""
import argparse
from pathlib import Path
import struct
import numpy as np
from ipc_state_codec import COMPACT_STATE_BYTES, DENSE_STATE_BYTES, expand_compact


def test_synthetic():
    rng = np.random.default_rng(42)
    masks = rng.integers(0, 2**32, size=(256, 32), dtype=np.uint32)
    masks[0] = 0
    masks[1] = 0xffffffff
    masks[2] = np.left_shift(np.uint32(1), np.arange(32, dtype=np.uint32))
    scalars = rng.uniform(-1, 1, (len(masks), 8)).astype("<f4")
    words = np.concatenate((masks, scalars.view("<u4")), axis=1).astype("<u4")
    expected = np.zeros((len(words), 41, 8, 8), dtype=np.float32)
    for sq in range(32):
        r, f = sq//4, 2*(sq%4)+(sq//4)%2
        expected[:, :32, r, f] = (masks >> sq) & 1
        expected[:, 32, r, f] = 1
    expected[:, 33:, :, :] = scalars[:, :, None, None]
    for n in (1, 17, 256):
        actual = expand_compact(words[:n])
        assert actual.tobytes() == expected[:n].tobytes()
    print("Compact state synthetic parity: bit-for-bit OK")


def test_fixture(path):
    raw = Path(path).read_bytes()
    n, = struct.unpack_from("<I", raw)
    record = COMPACT_STATE_BYTES + DENSE_STATE_BYTES
    if n < 32 or len(raw) != 4 + n * record:
        raise ValueError("invalid Rust IPC fixture size")
    # Fixed record strides: copy words and reference dense tensor separately.
    records = np.frombuffer(raw, np.uint8, offset=4).reshape(n, record)
    words = records[:, :COMPACT_STATE_BYTES].copy().view("<u4")
    expected = records[:, COMPACT_STATE_BYTES:].copy()
    actual = expand_compact(words).astype("<f4", copy=False)
    assert actual.tobytes() == expected.tobytes()
    print(f"Rust/Python compact tensor parity: bit-for-bit OK ({n} positions)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    test_synthetic()
    if args.fixture:
        test_fixture(args.fixture)
