"""Measure packed move decoding on real replay actions, without CUDA or writes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from dataset_format import TrainingShard, TRAINING_VALUE_UNSET
from inference_codec import DECODERS
from policy_normalization import NORMALIZERS


def read_moves(root, batch):
    raw, sides, counts = [], [], []
    positions = 0
    for path in sorted(root.rglob("*.rdz")):
        with TrainingShard(path) as shard:
            for i in range(len(shard)):
                sample = shard.raw_sample(i)
                if sample.value == TRAINING_VALUE_UNSET:
                    continue
                moves = shard.policies_for(sample)
                raw.extend(m.move for m in moves)
                sides.extend([((sample.history[0] >> 96) & 1)] * len(moves))
                counts.append(len(moves))
                positions += 1
                if positions == batch:
                    return (np.asarray(raw, dtype="<u8"), np.asarray(sides, np.uint8),
                            np.asarray(counts, np.int64))
    raise ValueError(f"only {positions} complete positions for batch {batch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if not 1 <= args.batch <= 256 or args.steps <= 0:
        parser.error("batch must be 1..256, steps positive")
    raw, side, counts = read_moves(args.replay, args.batch)
    ref = DECODERS["scalar"](raw, side)
    for x, y in zip(ref, DECODERS["vector"](raw, side)):
        np.testing.assert_array_equal(x, y)
    digest = hashlib.sha256(raw.tobytes() + side.tobytes()).hexdigest()
    results = {}
    for mode, decode in DECODERS.items():
        for _ in range(10):
            decode(raw, side)
        start = time.perf_counter()
        for _ in range(args.steps):
            decode(raw, side)
        elapsed = time.perf_counter() - start
        results[mode] = dict(ms_per_batch=elapsed * 1000 / args.steps,
                             moves_per_second=len(raw)*args.steps/elapsed)
    # Use the real legal-list lengths but fixed synthetic FP32 logits.
    # This measures only CPU normalization, not inference or network strength.
    logits = np.random.default_rng(42).normal(size=len(raw)).astype(np.float32)
    scalar = NORMALIZERS["scalar"](logits.copy(), counts)
    segmented = NORMALIZERS["segmented"](logits.copy(), counts)
    np.testing.assert_allclose(scalar, segmented, rtol=2e-6, atol=2e-7)
    normalizers = dict(max_abs=float(np.max(np.abs(scalar-segmented))) if len(raw) else 0.0)
    for mode, normalize in NORMALIZERS.items():
        for _ in range(10):
            normalize(logits.copy(), counts)
        start = time.perf_counter()
        for _ in range(args.steps):
            normalize(logits.copy(), counts)
        elapsed = time.perf_counter() - start
        normalizers[mode] = dict(ms_per_batch=elapsed * 1000 / args.steps,
                                 moves_per_second=len(raw)*args.steps/elapsed)
    print(json.dumps(dict(batch=args.batch, moves=len(raw), batch_sha256=digest,
                          steps=args.steps, exact=True, softmax=normalizers, **results)))


if __name__ == "__main__":
    main()
