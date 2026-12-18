"""Byte-level equivalence on CPU and actual CUDA, including Rust fixtures."""
import argparse
from pathlib import Path
import struct
import numpy as np
import torch

from device_state_codec import DeviceStateExpander
from ipc_state_codec import expand_compact, COMPACT_STATE_BYTES, DENSE_STATE_BYTES


def compare(words, expander, device, reference=None):
    if reference is None:
        reference = expand_compact(words).astype("<f4", copy=False).tobytes()
    with torch.inference_mode():
        inp = torch.as_tensor(words.view("<i4"), device=device)
        actual = expander(inp).cpu().numpy().astype("<f4", copy=False)
    assert actual.shape == (len(words), 41, 8, 8)
    assert actual.tobytes() == reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    expander = DeviceStateExpander(args.device)
    rng = np.random.default_rng(42)
    masks = rng.integers(0, 2**32, (256, 32), dtype=np.uint32)
    masks[0] = 0
    masks[1] = 0xffffffff
    masks[2] = np.left_shift(np.uint32(1), np.arange(32, dtype=np.uint32))
    scalars = rng.uniform(-1, 1, (256, 8)).astype("<f4")
    scalars[0, :2] = [-0.0, 1.0]
    words = np.concatenate((masks, scalars.view("<u4")), axis=1).astype("<u4")
    for n in (0, 1, 17, 150, 256):
        compare(words[:n], expander, args.device)
    if args.fixture:
        raw = args.fixture.read_bytes()
        n, = struct.unpack_from("<I", raw)
        record = COMPACT_STATE_BYTES + DENSE_STATE_BYTES
        assert n >= 32 and len(raw) == 4 + n * record
        records = np.frombuffer(raw, np.uint8, offset=4).reshape(n, record)
        words = records[:, :COMPACT_STATE_BYTES].copy().view("<u4")
        expected = records[:, COMPACT_STATE_BYTES:].copy()
        compare(words, expander, args.device, expected.tobytes())
        print(f"Rust fixture -> {args.device} expansion: {n} states byte-identical")
    print(f"Device expansion ({args.device}): bit-for-bit OK")


if __name__ == "__main__":
    main()
