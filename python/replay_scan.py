"""Ordered full verification of immutable RDZ files, with no persistent trust cache."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from functools import partial
import hashlib
from dataset_format import TrainingShard, HEADER_SIZE


def inspect_shard(path, *, minimum):
    path = Path(path)
    with TrainingShard(path) as shard:
        h = shard.header
        if h.model_version < minimum:
            return None
        if not len(shard) or shard.has_unfinished:
            raise ValueError(f"empty or unfinished replay: {path}")
        return (path, h.sample_count, h.policy_count, h.model_family, h.model_version,
                h.payload_crc32, hashlib.sha256(shard._mmap[HEADER_SIZE:]).hexdigest(),
                shard.trajectory_sha256)


def scan(paths, minimum, workers=0):
    inspect = partial(inspect_shard, minimum=minimum)
    if workers == 0:
        return [r for r in map(inspect, paths) if r is not None]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return [r for r in pool.map(inspect, paths, chunksize=32) if r is not None]
