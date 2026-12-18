"""Measure packed move decoding on real replay actions, without CUDA or writes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from dataset_format import TrainingShard, TRAINING_VALUE_UNSET
from inference_codec import DECODERS


def read_moves(root, batch):
    raw, sides = [], []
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
                positions += 1
                if positions == batch:
                    return np.asarray(raw, dtype="<u8"), np.asarray(sides, np.uint8)
    raise ValueError(f"only {positions} complete positions for batch {batch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if not 1 <= args.batch <= 256 or args.steps <= 0:
        parser.error("batch must be 1..256, steps positive")
    raw, side = read_moves(args.replay, args.batch)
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
    print(json.dumps(dict(batch=args.batch, moves=len(raw), batch_sha256=digest,
                          steps=args.steps, exact=True, **results)))


if __name__ == "__main__":
    main()
