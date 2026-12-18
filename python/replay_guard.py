"""Integrity checks for the immutable inputs of one training run."""
import hashlib
from dataset_format import TrainingShard


def fingerprint(folder):
    digest = hashlib.sha256()
    paths = sorted(folder.rglob("*.rdz"))
    if not paths:
        raise ValueError(f"empty replay: {folder}")
    for path in paths:
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prior_games(folder, family):
    games = set()
    for path in folder.rglob("*.rdz"):
        with TrainingShard(path) as shard:
            if (not len(shard) or shard.has_unfinished or shard.header.model_family != family
                    or shard.header.model_version != 1):
                raise ValueError(f"unexpected gen001 replay: {path}")
            games.add(shard.trajectory_sha256)
    if not games:
        raise ValueError("missing gen001 games")
    return sorted(games)
