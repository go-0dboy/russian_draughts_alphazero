import numpy as np

from policy_normalization import normalize_scalar, normalize_segmented


def compare(counts, logits):
    counts = np.asarray(counts, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float32)
    assert counts.sum() == logits.size
    scalar = normalize_scalar(logits.copy(), counts)
    got = logits.copy()
    assert normalize_segmented(got, counts) is got
    assert got.dtype == np.float32
    assert np.isfinite(got).all() and (got >= 0).all() and (got <= 1).all()
    np.testing.assert_allclose(got, scalar, rtol=2e-6, atol=2e-7)
    start = 0
    for count in counts:
        if count:
            np.testing.assert_allclose(got[start:start+count].sum(), 1.,
                                       rtol=0., atol=2e-6)
            if count == 1:
                assert got[start] == 1.
        start += count
    return float(np.max(np.abs(got - scalar))) if got.size else 0.


def test_normalization():
    max_error = 0.0
    for counts, logits in (
        ([], []), ([0,0],[]),
        ([0,1,0,2,0,1,0], [100., -1e5, 1e5, -42.]),
        ([4,4], [1000., 999., 998., -1000., -1e5, -1e5, -1e5, -1e5]),
        ([256], np.zeros(256, dtype=np.float32)),
        ([256]*256, np.zeros(65536, dtype=np.float32)),
    ):
        max_error = max(max_error, compare(counts, logits))
    rng = np.random.default_rng(42)
    for n in (1, 16, 128, 256):
        for cap in (8, 32, 257):
            counts = rng.integers(0, cap, size=n, dtype=np.int64)
            for scale in (.001, 1., 10., 1000.):
                logits = rng.normal(0., scale, int(counts.sum())).astype(np.float32)
                max_error = max(max_error, compare(counts, logits))
    # Legal lists are independent: large logits in a different position
    # cannot change the first position's output.
    a = normalize_segmented(np.array([1.,2.,1e4,-1e4], np.float32),
                            np.array([2,2], np.int64))
    b = normalize_segmented(np.array([1.,2.], np.float32),
                            np.array([2], np.int64))
    np.testing.assert_array_equal(a[:2], b)
    print(f"Segmented policy softmax OK, max abs difference {max_error:.3g}")


if __name__ == "__main__":
    test_normalization()
