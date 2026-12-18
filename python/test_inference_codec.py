"""Bit-for-bit packed move feature tests, runnable with NumPy alone."""
import numpy as np

from inference_codec import decode_move, decode_moves_scalar, decode_moves_vector


def compare(raw, side):
    ref = decode_moves_scalar(raw, side)
    got = decode_moves_vector(raw, side)
    assert len(ref) == len(got) == 4
    for a, b in zip(ref, got):
        assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
        np.testing.assert_array_equal(a, b)


def test_codec():
    # Quiet a3-b4, then a synthetic capture containing both extremes of
    # the 32-bit mask, plus explicit promotion and metadata fields.
    quiet = (8 << 37) | (12 << 32)
    fr, to, mask, meta = decode_move(quiet, 0)
    assert (fr, to) == (8, 12) and mask.sum() == 0
    assert (fr, to) == (31 - decode_move(quiet, 1)[0], 31 - decode_move(quiet, 1)[1])
    capture = ((1 << 31) | 1 | (7 << 32) | (4 << 37) | (1 << 42)
               | (1 << 44) | (1 << 45) | (2 << 46) | (1 << 50))
    compare(np.array([quiet, capture, quiet, capture], np.uint64),
            np.array([0, 0, 1, 1], np.uint8))
    # A single bit in each cell verifies black's rotation, including bit 31.
    raw = np.array([1 << sq for sq in range(32)] * 2, np.uint64)
    side = np.repeat(np.array([0, 1], np.uint8), 32)
    compare(raw, side)
    np.testing.assert_array_equal(decode_moves_vector(raw, side)[2][:32], np.eye(32, dtype=np.float32))
    np.testing.assert_array_equal(decode_moves_vector(raw, side)[2][32:], np.eye(32, dtype=np.float32)[:, ::-1])
    rng = np.random.default_rng(42)
    for n in (0, 1, 7, 31, 128, 1534, 65536):
        raw = rng.bit_generator.random_raw(n)
        sides = rng.integers(0, 2, size=n, dtype=np.uint8)
        compare(raw, sides)
    print("Scalar/vector move feature parity: bit-for-bit OK")


if __name__ == "__main__":
    test_codec()
