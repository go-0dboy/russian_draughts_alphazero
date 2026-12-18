"""Stable membership for immutable RDZ payloads, independent of worker paths."""
import hashlib
from pathlib import Path


def shard_identity(x):
    return (str(x[6]), int(x[3]), int(x[4]), int(x[5]), int(x[1]), int(x[2]))


def identity_text(identity):
    return "|".join(map(str, identity))


def split_score(identity, seed):
    key = (seed & ((1 << 64) - 1)).to_bytes(8, "little")
    return int.from_bytes(hashlib.blake2b(identity[0].encode("ascii"), key=key,
                                         digest_size=8).digest(), "little")


def window(info, limit):
    if limit < 0:
        raise ValueError("negative replay window")
    def order(x):
        path = Path(x[0])
        return x[4], path.parent.parent.name, path.name, str(x[6])
    unique = {x[6]: x for x in sorted(info, key=order)}
    return sorted(unique.values(), key=order)[-limit:]


def split_shards(info, val_fraction, seed, prior_games=()):
    train, val = [], []
    for x in sorted(info, key=shard_identity):
        key = x[7]
        score = split_score((key,), seed)
        if score < int(val_fraction * (1 << 64)):
            if key not in prior_games:
                val.append(x)
        else:
            train.append(x)
    return train, val
