"""Private binary pipe protocol for the Rust batched evaluator (AZG1)."""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch

from model_io import load_rdnn, network_for_file
from inference_codec import DECODERS
from policy_normalization import NORMALIZERS

MAX_BATCH = 256
# Must match DEFAULT_MOVE_BUFFER_CAPACITY. Check before decoding/allocating.
MAX_MOVES_PER_STATE = 256
STATE_BYTES = 41 * 64 * 4


def read_exact(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("truncated inference request")
    return data


def read_payload(src, n):
    states = np.empty((n, 41, 8, 8), dtype=np.float32)
    raw_parts = []
    counts = np.empty(n, dtype=np.int64)
    sides = np.empty(n, dtype=np.uint8)
    for lane in range(n):
        count, side = struct.unpack("<IB", read_exact(src, 5))
        if count > MAX_MOVES_PER_STATE or side > 1:
            raise ValueError("invalid move count or side")
        states[lane] = np.frombuffer(read_exact(src, STATE_BYTES), dtype="<f4").reshape(41, 8, 8)
        raw_parts.append(np.frombuffer(read_exact(src, count * 8), dtype="<u8"))
        counts[lane], sides[lane] = count, side
    return states, raw_parts, counts, sides


class BatchProfile:
    """Optional worker-side stage timing; synchronizes CUDA only when enabled.

    Reading includes time waiting for the payload in the OS pipe. Does not
    include Rust serialization, request queuing, or the wait for the first byte.
    JSON goes strictly to stderr; stdout remains the binary protocol.
    """
    def __init__(self, every, mode, device, softmax="scalar"):
        self.every, self.mode, self.device = every, mode, str(device)
        self.softmax = softmax
        self.total_batches = 0
        self.reset()

    def reset(self):
        self.batches = self.positions = self.moves = self.request_bytes = self.reply_bytes = 0
        self.times = {}

    def begin(self):
        self.last = time.perf_counter_ns()

    def mark(self, name):
        now = time.perf_counter_ns()
        self.times[name] = self.times.get(name, 0) + now - self.last
        self.last = now

    def finish(self, n, moves):
        self.batches += 1
        self.total_batches += 1
        self.positions += n
        self.moves += moves
        self.request_bytes += 4 + n * (5 + STATE_BYTES) + moves * 8
        self.reply_bytes += 4 * (3 * n + moves)
        if self.batches >= self.every:
            print("AZ_NN_PROFILE " + json.dumps(dict(
                codec=self.mode, softmax=self.softmax, device=self.device, total_batches=self.total_batches,
                batches=self.batches, positions=self.positions, moves=self.moves,
                request_bytes=self.request_bytes, reply_bytes=self.reply_bytes,
                stage_ms={k: v / 1e6 for k, v in self.times.items()},
            )), file=sys.stderr, flush=True)
            self.reset()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    mode = os.environ.get("AZ_TORCH_CODEC", "vector")
    if mode not in DECODERS:
        raise ValueError("AZ_TORCH_CODEC must be scalar or vector")
    softmax = os.environ.get("AZ_TORCH_SOFTMAX", "segmented")
    if softmax not in NORMALIZERS:
        raise ValueError("AZ_TORCH_SOFTMAX must be scalar or segmented")
    every = int(os.environ.get("AZ_TORCH_PROFILE_EVERY", "0"))
    if not 0 <= every <= 1_000_000:
        raise ValueError("AZ_TORCH_PROFILE_EVERY must be 0..1000000")
    decode = DECODERS[mode]
    normalize = NORMALIZERS[softmax]
    torch.set_num_threads(1)
    net = network_for_file(args.model)
    meta = load_rdnn(net, args.model)
    device = torch.device(args.device)
    net.to(device).eval()
    profile = BatchProfile(every, mode, device, softmax) if every else None
    sync_gpu = profile is not None and device.type == "cuda"
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    dst.write(struct.pack("<4sQQI", b"AZG1", meta.model_family, meta.model_version, meta.payload_crc32))
    dst.flush()
    with torch.inference_mode():
        while True:
            prefix = src.read(4)
            if not prefix:
                break
            if len(prefix) != 4:
                raise EOFError("truncated batch header")
            n, = struct.unpack("<I", prefix)
            if not 1 <= n <= MAX_BATCH:
                raise ValueError("invalid batch size")
            if profile:
                profile.begin()
            states, parts, counts, sides = read_payload(src, n)
            if profile:
                profile.mark("read")
            owners = np.repeat(np.arange(n, dtype=np.int64), counts)
            raw = np.concatenate(parts)
            fr, to, mask, features = decode(raw, sides[owners])
            if profile:
                profile.mark("decode")
            inputs = [torch.as_tensor(x, device=device) for x in
                      (states, owners, fr, to, mask, features)]
            if sync_gpu:
                torch.cuda.synchronize(device)
            if profile:
                profile.mark("h2d")
            wdl, logits = net(*inputs)
            if sync_gpu:
                torch.cuda.synchronize(device)
            if profile:
                profile.mark("forward")
            wdl = wdl.softmax(1).cpu().numpy()
            # Apply independent softmax over each legal board policy.
            policy = logits.cpu().numpy()
            if profile:
                profile.mark("d2h_wdl")
            normalize(policy, counts)
            if profile:
                profile.mark("policy_softmax")
            dst.write(wdl.astype("<f4", copy=False).tobytes())
            dst.write(policy.astype("<f4", copy=False).tobytes())
            dst.flush()
            if profile:
                profile.mark("write")
                profile.finish(n, len(raw))


if __name__ == "__main__":
    main()
