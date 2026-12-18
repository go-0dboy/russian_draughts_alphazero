from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from inference_codec import decode_move

from dataset_format import (
    TRAINING_FLAG_BOARD_POLICY_VALID,
    TRAINING_FLAG_HAS_DRAW_CLAIM,
    TRAINING_VALUE_UNSET,
    RawSample,
    TrainingShard,
)

PLAYABLE_CELLS = []
for sq in range(32):
    rank = sq // 4
    pos = sq & 3
    file = pos * 2 + (rank & 1)
    PLAYABLE_CELLS.append(rank * 8 + file)
PLAYABLE_CELLS = np.asarray(PLAYABLE_CELLS, dtype=np.int64)


def _decode_position_key(key: int) -> tuple[int, int, int, int]:
    white = key & 0xFFFF_FFFF
    black = (key >> 32) & 0xFFFF_FFFF
    kings = (key >> 64) & 0xFFFF_FFFF
    side = (key >> 96) & 1
    return white, black, kings, side


def _canonical_square(sq: int, current_side: int) -> int:
    return sq if current_side == 0 else 31 - sq


def _side_relative(code: int, current_side: int) -> float:
    if code == 0:
        return 0.0
    if code == 1:
        return 1.0 if current_side == 0 else -1.0
    if code == 2:
        return 1.0 if current_side == 1 else -1.0
    return 0.0


def _state_scalars(sample: RawSample, current_side: int):
    return (
        min(sample.current_repetitions / 3.0, 1.0),
        min(sample.reversible_len / 128.0, 1.0),
        min(sample.material_unchanged_plies / 60.0, 1.0),
        min(sample.king_only_plies / 25.0, 1.0),
        min(sample.three_vs_one_moves / 15.0, 1.0),
        min(sample.big_road_chase_moves / 5.0, 1.0),
        _side_relative(sample.three_vs_one_side, current_side),
        _side_relative(sample.big_road_chaser, current_side),
    )


def encode_state(sample: RawSample) -> torch.Tensor:
    x = torch.zeros((41, 8, 8), dtype=torch.float32)
    if sample.history_len == 0:
        return x
    _, _, _, current_side = _decode_position_key(sample.history[0])
    for h in range(min(sample.history_len, 8)):
        white, black, kings, _ = _decode_position_key(sample.history[h])
        self_bits, opp_bits = (white, black) if current_side == 0 else (black, white)
        boards = (self_bits & ~kings, self_bits & kings, opp_bits & ~kings, opp_bits & kings)
        for kind, bits0 in enumerate(boards):
            bits = bits0 & 0xFFFF_FFFF
            while bits:
                lsb = bits & -bits
                sq = lsb.bit_length() - 1
                bits ^= lsb
                csq = _canonical_square(sq, current_side)
                cell = int(PLAYABLE_CELLS[csq])
                x[h * 4 + kind, cell // 8, cell % 8] = 1.0
    for cell in PLAYABLE_CELLS:
        x[32, int(cell) // 8, int(cell) % 8] = 1.0
    scalars = _state_scalars(sample, current_side)
    for i, v in enumerate(scalars):
        x[33 + i].fill_(float(v))
    return x




def encode_states_vector(samples) -> torch.Tensor:
    """Experimental batch plane construction; exact FP32 scalar semantics."""
    n = len(samples)
    boards = np.zeros((n, 8, 4), dtype=np.uint32)
    sides = np.zeros(n, dtype=np.bool_)
    valid = np.zeros(n, dtype=np.bool_)
    scalars = np.zeros((n, 8), dtype=np.float32)
    for i, sample in enumerate(samples):
        if sample.history_len == 0:
            continue
        valid[i] = True
        _, _, _, side = _decode_position_key(sample.history[0])
        sides[i] = bool(side)
        scalars[i] = _state_scalars(sample, side)
        for h in range(min(sample.history_len, 8)):
            white, black, kings, _ = _decode_position_key(sample.history[h])
            own, opp = (white, black) if side == 0 else (black, white)
            boards[i, h] = (own & ~kings, own & kings, opp & ~kings, opp & kings)
    # Reverse square order for the current black side, including old history.
    shifts = np.arange(32, dtype=np.uint32)
    shifts = np.where(sides[:, None], shifts[::-1], shifts)
    bits = (boards.reshape(n, 32, 1) >> shifts[:, None, :]) & np.uint32(1)
    states = np.zeros((n, 41, 64), dtype=np.float32)
    states[:, :32, PLAYABLE_CELLS] = bits
    states[:, 32, PLAYABLE_CELLS] = 1.0
    states[:, 33:] = scalars[:, :, None]
    states[~valid] = 0.0
    return torch.from_numpy(states.reshape(n, 41, 8, 8))


def _training_item(shard: TrainingShard, sample_index: int, defer_state: bool = False):
    s = shard.raw_sample(sample_index)
    state = s if defer_state else encode_state(s)
    _, _, _, current_side = _decode_position_key(s.history[0])
    policies = shard.policies_for(s)
    moves = [decode_move(p.move, current_side) for p in policies]
    visits = torch.tensor([p.visits for p in policies], dtype=torch.float32)
    return {
        "state": state,
        "value": int(s.value),
        "policy_valid": bool(s.policy_flags & TRAINING_FLAG_BOARD_POLICY_VALID),
        "has_draw_claim": bool(s.policy_flags & TRAINING_FLAG_HAS_DRAW_CLAIM),
        "claim_visits": int(s.claim_visits),
        "moves": moves,
        "visits": visits,
    }


class TorchTrainingDataset(torch.utils.data.Dataset):
    def __init__(self, shard: TrainingShard, require_final_value: bool = True):
        self.shard = shard
        self.indices = []
        for i in range(len(shard)):
            s = shard.raw_sample(i)
            if require_final_value and s.value == TRAINING_VALUE_UNSET:
                continue
            self.indices.append(i)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        return _training_item(self.shard, self.indices[item])


class MixedReplayDataset(torch.utils.data.Dataset):
    """Global sample index over immutable shards with a bounded mmap LRU.

    `shard_entries` can contain paths or `(path, sample_count)` tuples.  The
    trainer already performs full CRC/semantic preflight, so when counts are
    supplied this class can avoid reopening every shard merely to discover its
    length.  Runtime shard opens skip repeated CRC/semantic scans and keep at
    most `max_open_shards` file descriptors/mappings alive per Dataset object.
    """

    def __init__(
        self,
        shard_entries,
        require_final_value: bool = True,
        max_open_shards: int = 32,
        prevalidated: bool = False,
        batch_state: bool = False,
    ):
        if max_open_shards <= 0:
            raise ValueError("max_open_shards must be positive")
        self.require_final_value = require_final_value
        self.max_open_shards = int(max_open_shards)
        self.prevalidated = bool(prevalidated)
        self.batch_state = bool(batch_state)
        self.paths: list[Path] = []
        self.indices: list[tuple[int, int]] = []
        self.ends = []
        self.counts = []
        self._cache: OrderedDict[int, TrainingShard] = OrderedDict()

        for shard_id, entry in enumerate(shard_entries):
            if isinstance(entry, tuple):
                path = Path(entry[0])
                expected_count = int(entry[1])
            else:
                path = Path(entry)
                expected_count = None
            self.paths.append(path)

            if prevalidated and expected_count is not None:
                self.counts.append(expected_count)
                self.ends.append((self.ends[-1] if self.ends else 0) + expected_count)
                continue
            if prevalidated:
                raise ValueError("prevalidated replay needs per-shard counts")
            with TrainingShard(path) as shard:
                if expected_count is not None and len(shard) != expected_count:
                    raise ValueError(
                        f"shard sample count changed after preflight: {path}: "
                        f"{len(shard)} != {expected_count}"
                    )
                for sample_id in range(len(shard)):
                    if require_final_value:
                        s = shard.raw_sample(sample_id)
                        if s.value == TRAINING_VALUE_UNSET:
                            continue
                    self.indices.append((shard_id, sample_id))

    def _get_shard(self, shard_id: int) -> TrainingShard:
        shard = self._cache.pop(shard_id, None)
        if shard is not None:
            self._cache[shard_id] = shard
            return shard

        path = self.paths[shard_id]
        # Immutable replay was fully checked during trainer preflight. Repeating
        # CRC + semantic scans on every LRU re-open would make large replay I/O
        # quadratic in practice.
        shard = TrainingShard(path, verify_crc=False, verify_semantics=False)
        if self.prevalidated and len(shard) != self.counts[shard_id]:
            shard.close()
            raise ValueError(f"replay size changed: {path}")
        self._cache[shard_id] = shard
        while len(self._cache) > self.max_open_shards:
            _old_id, old = self._cache.popitem(last=False)
            old.close()
        return shard

    @property
    def open_shards(self) -> int:
        return len(self._cache)

    def close(self):
        while self._cache:
            _shard_id, shard = self._cache.popitem(last=False)
            shard.close()

    def __getstate__(self):
        # Never pickle/fork live mmap/file objects into a DataLoader worker.
        state = self.__dict__.copy()
        state["_cache"] = OrderedDict()
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __len__(self) -> int:
        return self.ends[-1] if self.ends else len(self.indices)

    def __getitem__(self, item: int):
        if self.prevalidated:
            if item < 0:
                item += len(self)
            if not 0 <= item < len(self):
                raise IndexError(item)
            shard_id = bisect_right(self.ends, item)
            sample_id = item - (self.ends[shard_id-1] if shard_id else 0)
        else:
            shard_id, sample_id = self.indices[item]
        return _training_item(self._get_shard(shard_id), sample_id, self.batch_state)


def collate_training(batch):
    states = torch.stack([b["state"] for b in batch], dim=0)
    return _collate_training(batch, states)


def collate_training_vector(batch):
    states = encode_states_vector([b["state"] for b in batch])
    return _collate_training(batch, states)


def _collate_training(batch, states):
    values = torch.tensor([b["value"] for b in batch], dtype=torch.long)
    owners, from_sq, to_sq, capmasks, metas, visits = [], [], [], [], [], []
    ranges = []
    offset = 0
    for owner, b in enumerate(batch):
        start = offset
        for (fr, to, cap, meta), visit in zip(b["moves"], b["visits"]):
            owners.append(owner)
            from_sq.append(fr)
            to_sq.append(to)
            capmasks.append(cap)
            metas.append(meta)
            visits.append(float(visit))
            offset += 1
        ranges.append((start, offset, b["policy_valid"]))
    if offset:
        owners_t = torch.tensor(owners, dtype=torch.long)
        from_t = torch.tensor(from_sq, dtype=torch.long)
        to_t = torch.tensor(to_sq, dtype=torch.long)
        cap_t = torch.from_numpy(np.stack(capmasks)).float()
        meta_t = torch.from_numpy(np.stack(metas)).float()
        visits_t = torch.tensor(visits, dtype=torch.float32)
    else:
        owners_t = torch.empty((0,), dtype=torch.long)
        from_t = torch.empty((0,), dtype=torch.long)
        to_t = torch.empty((0,), dtype=torch.long)
        cap_t = torch.empty((0, 32), dtype=torch.float32)
        meta_t = torch.empty((0, 8), dtype=torch.float32)
        visits_t = torch.empty((0,), dtype=torch.float32)
    policy_valid_t = torch.tensor([b["policy_valid"] for b in batch], dtype=torch.bool)
    return {
        "states": states,
        "values": values,
        "owners": owners_t,
        "from_sq": from_t,
        "to_sq": to_t,
        "capmask": cap_t,
        "meta": meta_t,
        "visits": visits_t,
        "policy_valid": policy_valid_t,
        "ranges": ranges,
    }
