from __future__ import annotations

import dataclasses
import hashlib
import mmap
import struct
import zlib
from pathlib import Path

DATASET_MAGIC = b"RDZDATA\0"
DATASET_FORMAT_VERSION = 1
HEADER_SIZE = 64
SAMPLE_SIZE = 168
POLICY_SIZE = 16
NETWORK_HISTORY = 8
MOVE_LAYOUT_VERSION = 1
NETWORK_INPUT_SCHEMA_VERSION = 1
TRAINING_VALUE_UNSET = 2
TRAINING_FLAG_BOARD_POLICY_VALID = 1 << 0
TRAINING_FLAG_HAS_DRAW_CLAIM = 1 << 1


@dataclasses.dataclass(frozen=True)
class DatasetHeader:
    sample_count: int
    policy_count: int
    payload_crc32: int
    model_family: int
    model_version: int


@dataclasses.dataclass(frozen=True)
class RawSample:
    history: tuple[int, ...]
    history_len: int
    current_repetitions: int
    reversible_len: int
    material_unchanged_plies: int
    king_only_plies: int
    three_vs_one_moves: int
    big_road_chase_moves: int
    three_vs_one_side: int
    big_road_chaser: int
    selected: int
    policy_offset: int
    policy_len: int
    policy_flags: int
    claim_visits: int
    root_value: float
    value: int


@dataclasses.dataclass(frozen=True)
class RawPolicy:
    move: int
    visits: int


class TrainingShard:
    """Layout/CRC reader with no NumPy or PyTorch dependency."""

    def __init__(self, path: str | Path, verify_crc: bool = True, verify_semantics: bool = True):
        self.path = Path(path)
        self._file = self.path.open("rb")
        try:
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            if len(self._mmap) < HEADER_SIZE:
                raise ValueError("dataset too small")
            self.header = self._parse_header(self._mmap[:HEADER_SIZE])
            expected = HEADER_SIZE + self.header.sample_count * SAMPLE_SIZE + self.header.policy_count * POLICY_SIZE
            if len(self._mmap) != expected:
                raise ValueError(f"dataset size mismatch: got {len(self._mmap)}, expected {expected}")
            if verify_crc:
                crc = zlib.crc32(self._mmap[HEADER_SIZE:]) & 0xFFFF_FFFF
                if crc != self.header.payload_crc32:
                    raise ValueError(f"CRC mismatch: {crc:08x} != {self.header.payload_crc32:08x}")
            if verify_semantics:
                self.validate_semantics()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        mm = getattr(self, "_mmap", None)
        f = getattr(self, "_file", None)
        if mm is not None and not mm.closed:
            mm.close()
        if f is not None and not f.closed:
            f.close()

    def __enter__(self) -> "TrainingShard":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def _parse_header(b: bytes) -> DatasetHeader:
        if b[:8] != DATASET_MAGIC:
            raise ValueError("bad dataset magic")
        version, header_size, sample_size, policy_size, history = struct.unpack_from("<5H", b, 8)
        sample_count, policy_count, crc, move_layout, input_schema = struct.unpack_from("<5I", b, 20)
        model_family, model_version = struct.unpack_from("<2Q", b, 40)
        if version != DATASET_FORMAT_VERSION:
            raise ValueError(f"unsupported dataset version {version}")
        if (header_size, sample_size, policy_size, history) != (HEADER_SIZE, SAMPLE_SIZE, POLICY_SIZE, NETWORK_HISTORY):
            raise ValueError("dataset layout mismatch")
        if move_layout != MOVE_LAYOUT_VERSION or input_schema != NETWORK_INPUT_SCHEMA_VERSION:
            raise ValueError("dataset semantic schema mismatch")
        return DatasetHeader(sample_count, policy_count, crc, model_family, model_version)

    def __len__(self) -> int:
        return self.header.sample_count

    def raw_sample(self, index: int) -> RawSample:
        if not 0 <= index < len(self):
            raise IndexError(index)
        base = HEADER_SIZE + index * SAMPLE_SIZE
        history = tuple(int.from_bytes(self._mmap[base + i * 16: base + (i + 1) * 16], "little") for i in range(8))
        p = base + 128
        history_len, repetitions = struct.unpack_from("<BB", self._mmap, p); p += 2
        reversible_len, = struct.unpack_from("<H", self._mmap, p); p += 2
        material, king_only, three, big, three_side, big_chaser = struct.unpack_from("<6B", self._mmap, p); p += 6
        p += 2
        selected, = struct.unpack_from("<Q", self._mmap, p); p += 8
        policy_offset, = struct.unpack_from("<I", self._mmap, p); p += 4
        policy_len, policy_flags = struct.unpack_from("<HH", self._mmap, p); p += 4
        claim_visits, = struct.unpack_from("<I", self._mmap, p); p += 4
        root_value, = struct.unpack_from("<f", self._mmap, p); p += 4
        value, = struct.unpack_from("<b", self._mmap, p)
        return RawSample(
            history, history_len, repetitions, reversible_len, material, king_only, three, big,
            three_side, big_chaser, selected, policy_offset, policy_len, policy_flags,
            claim_visits, root_value, value,
        )

    def raw_policy(self, index: int) -> RawPolicy:
        if not 0 <= index < self.header.policy_count:
            raise IndexError(index)
        base = HEADER_SIZE + self.header.sample_count * SAMPLE_SIZE + index * POLICY_SIZE
        move, visits, _reserved = struct.unpack_from("<QII", self._mmap, base)
        return RawPolicy(move, visits)

    def policies_for(self, sample: RawSample) -> list[RawPolicy]:
        return [self.raw_policy(sample.policy_offset + i) for i in range(sample.policy_len)]


    @staticmethod
    def _position_parts(key: int) -> tuple[int, int, int, int]:
        white = key & 0xFFFF_FFFF
        black = (key >> 32) & 0xFFFF_FFFF
        kings = (key >> 64) & 0xFFFF_FFFF
        side = (key >> 96) & 1
        canonical = white | (black << 32) | (kings << 64) | (side << 96)
        if canonical != key:
            raise ValueError("position key contains unsupported high bits")
        if white & black:
            raise ValueError("position has overlapping white/black pieces")
        occupied = white | black
        if kings & ~occupied:
            raise ValueError("position has king bits without pieces")
        if white.bit_count() > 12 or black.bit_count() > 12:
            raise ValueError("position has more than 12 pieces for a side")
        return white, black, kings, side

    @staticmethod
    def _validate_packed_move(move: int, position_key: int) -> None:
        if move == 0:
            return
        white, black, kings, side = TrainingShard._position_parts(position_key)
        captures = move & 0xFFFF_FFFF
        to_sq = (move >> 32) & 0x1F
        from_sq = (move >> 37) & 0x1F
        promotes = (move >> 42) & 1
        moving_king = (move >> 43) & 1
        ends_king = (move >> 44) & 1
        is_capture = (move >> 45) & 1
        cap_count = (move >> 46) & 0xF
        cap_kings = (move >> 50) & 0xF
        order_key = (move >> 54) & 0x3FF
        ours = white if side == 0 else black
        enemy = black if side == 0 else white
        if captures & ~enemy:
            raise ValueError("move capture mask contains a non-enemy piece")
        if not ((ours >> from_sq) & 1):
            raise ValueError("move source does not contain side-to-move piece")
        if moving_king != ((kings >> from_sq) & 1):
            raise ValueError("move moving-king cache disagrees with position")
        if bool(is_capture) != bool(captures):
            raise ValueError("move capture flag disagrees with capture mask")
        if cap_count != captures.bit_count():
            raise ValueError("move capture-count cache disagrees with capture mask")
        if cap_kings != (captures & kings).bit_count():
            raise ValueError("move captured-kings cache disagrees with position")
        if ends_king != (moving_king or promotes):
            raise ValueError("move end-king cache is inconsistent")
        expected_order = 0
        if is_capture:
            expected_order = (1 << 9) | (cap_count << 5) | (cap_kings << 1) | promotes
        elif promotes:
            expected_order = 1
        if order_key != expected_order:
            raise ValueError("move ordering cache is inconsistent")
        if to_sq != from_sq and ((white | black) >> to_sq) & 1:
            raise ValueError("move destination is occupied")
        if not is_capture:
            fr, tr = from_sq // 4, to_sq // 4
            ff, tf = 2*(from_sq & 3)+(fr & 1), 2*(to_sq & 3)+(tr & 1)
            dr, df = tr-fr, tf-ff
            if abs(dr) != abs(df) or dr == 0:
                raise ValueError("quiet move is not diagonal")
            if moving_king:
                for i in range(1, abs(dr)):
                    r = fr + i*(1 if dr > 0 else -1)
                    f = ff + i*(1 if df > 0 else -1)
                    if ((white | black) >> (r*4+f//2)) & 1:
                        raise ValueError("quiet king move crosses a piece")
                if promotes:
                    raise ValueError("a king cannot promote again")
            else:
                if dr != (1 if side == 0 else -1):
                    raise ValueError("illegal quiet man move")
                if bool(promotes) != (tr == (7 if side == 0 else 0)):
                    raise ValueError("incorrect quiet promotion")

    def validate_semantics(self) -> None:
        trajectory = hashlib.sha256()
        self.has_unfinished = False
        expected_policy_offset = 0
        known_flags = TRAINING_FLAG_BOARD_POLICY_VALID | TRAINING_FLAG_HAS_DRAW_CLAIM
        for i in range(len(self)):
            s = self.raw_sample(i)
            # Current position and actual action only. Search targets, outcome
            # and engine metadata must not change holdout membership.
            trajectory.update(s.history[0].to_bytes(16, "little"))
            trajectory.update((s.selected & ((1 << 42) - 1)).to_bytes(8, "little"))
            self.has_unfinished |= s.value == TRAINING_VALUE_UNSET
            if not 1 <= s.history_len <= NETWORK_HISTORY:
                raise ValueError(f"sample {i}: invalid history length {s.history_len}")
            if s.value not in (-1, 0, 1, TRAINING_VALUE_UNSET):
                raise ValueError(f"sample {i}: invalid training value {s.value}")
            if not (-1.000001 <= s.root_value <= 1.000001):
                raise ValueError(f"sample {i}: root value outside [-1,1]")
            if s.policy_flags & ~known_flags:
                raise ValueError(f"sample {i}: unknown policy flags")
            if s.three_vs_one_side not in (0, 1, 2) or s.big_road_chaser not in (0, 1, 2):
                raise ValueError(f"sample {i}: invalid side code")
            for h in range(s.history_len):
                _w, _b, _k, side = self._position_parts(s.history[h])
                if h and side == ((s.history[h - 1] >> 96) & 1):
                    raise ValueError(f"sample {i}: history side-to-move does not alternate")
            if any(s.history[h] != 0 for h in range(s.history_len, NETWORK_HISTORY)):
                raise ValueError(f"sample {i}: non-zero history beyond history_len")
            if s.policy_offset != expected_policy_offset:
                raise ValueError(f"sample {i}: non-contiguous policy range")
            end = s.policy_offset + s.policy_len
            if end > self.header.policy_count:
                raise ValueError(f"sample {i}: policy range outside payload")
            expected_policy_offset = end
            seen = set()
            board_visits = 0
            for pidx in range(s.policy_offset, end):
                p = self.raw_policy(pidx)
                if p.move == 0 or p.move in seen:
                    raise ValueError(f"sample {i}: empty or duplicate board move")
                seen.add(p.move)
                self._validate_packed_move(p.move, s.history[0])
                board_visits += p.visits
            board_valid = bool(s.policy_flags & TRAINING_FLAG_BOARD_POLICY_VALID)
            has_claim = bool(s.policy_flags & TRAINING_FLAG_HAS_DRAW_CLAIM)
            if board_valid != (board_visits > 0):
                raise ValueError(f"sample {i}: board-policy flag disagrees with visits")
            if s.claim_visits and not has_claim:
                raise ValueError(f"sample {i}: claim visits without claim flag")
            if board_visits + s.claim_visits <= 0:
                raise ValueError(f"sample {i}: zero total policy visits")
            if s.selected:
                self._validate_packed_move(s.selected, s.history[0])
                if s.selected not in seen:
                    raise ValueError(f"sample {i}: selected move is not in board policy")
            elif not has_claim:
                raise ValueError(f"sample {i}: empty selected move without draw-claim action")
        if expected_policy_offset != self.header.policy_count:
            raise ValueError("orphan policy entries at end of shard")
        self.trajectory_sha256 = trajectory.hexdigest()
