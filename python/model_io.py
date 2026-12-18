from __future__ import annotations

import dataclasses
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from model import (
    CHANNELS, INPUT_PLANES, POLICY_FEATURES, POLICY_HIDDEN, RESIDUAL_BLOCKS,
    VALUE_HIDDEN, RussianDraughtsNet,
)

MAGIC = b"RDZNN001"
FORMAT_VERSION = 1
HEADER_SIZE = 64
ARCHITECTURE_ID = 2
INPUT_SCHEMA = 1
MOVE_LAYOUT = 1
MODEL_FAMILY = 0x52445A4E4E303031


@dataclasses.dataclass(frozen=True)
class ModelMetadata:
    model_family: int
    model_version: int
    weight_count: int
    payload_crc32: int


def ordered_tensors(model: RussianDraughtsNet):
    yield model.stem.weight
    yield model.stem.bias
    for block in model.blocks:
        yield block.conv1.weight
        yield block.conv1.bias
        yield block.conv2.weight
        yield block.conv2.bias
    yield model.value_fc1.weight
    yield model.value_fc1.bias
    yield model.value_fc2.weight
    yield model.value_fc2.bias
    yield model.policy_fc1.weight
    yield model.policy_fc1.bias
    yield model.policy_fc2.weight
    yield model.policy_fc2.bias


def expected_weight_count(model: RussianDraughtsNet) -> int:
    return sum(t.numel() for t in ordered_tensors(model))


def flatten_weights(model: RussianDraughtsNet) -> np.ndarray:
    chunks = [
        t.detach().cpu().contiguous().numpy().astype("<f4", copy=False).reshape(-1)
        for t in ordered_tensors(model)
    ]
    return np.concatenate(chunks)


def _parse_header(data: bytes, expected_weights: int) -> ModelMetadata:
    if len(data) < HEADER_SIZE:
        raise ValueError("model too small")
    if data[:8] != MAGIC:
        raise ValueError("bad model magic")
    values = struct.unpack_from("<10H", data, 8)
    version, header_size, arch, planes, channels, blocks, vhidden, phidden, pfeatures, _ = values
    if version != FORMAT_VERSION or header_size != HEADER_SIZE:
        raise ValueError("unsupported model format")
    if (arch, planes, channels, blocks, vhidden, phidden, pfeatures) != (
        ARCHITECTURE_ID, INPUT_PLANES, CHANNELS, RESIDUAL_BLOCKS,
        VALUE_HIDDEN, POLICY_HIDDEN, POLICY_FEATURES,
    ):
        raise ValueError("model architecture mismatch")
    weight_count, = struct.unpack_from("<I", data, 28)
    family, model_version = struct.unpack_from("<QQ", data, 32)
    crc, input_schema, move_layout, _ = struct.unpack_from("<IIII", data, 48)
    if input_schema != INPUT_SCHEMA or move_layout != MOVE_LAYOUT:
        raise ValueError("model semantic schema mismatch")
    if weight_count != expected_weights:
        raise ValueError(f"weight count mismatch: {weight_count} != {expected_weights}")
    return ModelMetadata(family, model_version, weight_count, crc)


def load_rdnn(model: RussianDraughtsNet, path: str | Path) -> ModelMetadata:
    if model.channels != CHANNELS or len(model.blocks) != RESIDUAL_BLOCKS:
        raise ValueError("RDNN requires the production 6x64 architecture")
    path = Path(path)
    data = path.read_bytes()
    expected = expected_weight_count(model)
    meta = _parse_header(data, expected)
    expected_size = HEADER_SIZE + meta.weight_count * 4
    if len(data) != expected_size:
        raise ValueError(f"model size mismatch: {len(data)} != {expected_size}")
    payload = data[HEADER_SIZE:]
    crc = zlib.crc32(payload) & 0xFFFF_FFFF
    if crc != meta.payload_crc32:
        raise ValueError(f"model CRC mismatch: {crc:08x} != {meta.payload_crc32:08x}")
    weights = np.frombuffer(payload, dtype="<f4")
    if not np.isfinite(weights).all():
        raise ValueError("model contains non-finite weights")

    offset = 0
    with torch.no_grad():
        for tensor in ordered_tensors(model):
            count = tensor.numel()
            chunk = weights[offset:offset + count].reshape(tuple(tensor.shape))
            tensor.copy_(torch.from_numpy(chunk.copy()).to(dtype=tensor.dtype, device=tensor.device))
            offset += count
    assert offset == meta.weight_count
    return meta


def export_rdnn(model: RussianDraughtsNet, path: str | Path, model_version: int, model_family: int = MODEL_FAMILY) -> ModelMetadata:
    if model.channels != CHANNELS or len(model.blocks) != RESIDUAL_BLOCKS:
        raise ValueError("RDNN requires the production 6x64 architecture")
    path = Path(path)
    weights = flatten_weights(model)
    payload = weights.tobytes(order="C")
    crc = zlib.crc32(payload) & 0xFFFF_FFFF
    header = bytearray(HEADER_SIZE)
    header[:8] = MAGIC
    struct.pack_into(
        "<10H", header, 8,
        FORMAT_VERSION, HEADER_SIZE, ARCHITECTURE_ID, INPUT_PLANES, CHANNELS,
        RESIDUAL_BLOCKS, VALUE_HIDDEN, POLICY_HIDDEN, POLICY_FEATURES, 0,
    )
    struct.pack_into("<I", header, 28, weights.size)
    struct.pack_into("<QQ", header, 32, model_family, model_version)
    struct.pack_into("<IIII", header, 48, crc, INPUT_SCHEMA, MOVE_LAYOUT, 0)
    path.write_bytes(header + payload)
    return ModelMetadata(model_family, model_version, int(weights.size), crc)
