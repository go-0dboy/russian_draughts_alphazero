"""Private binary pipe protocol for the Rust batched evaluator (AZG1)."""
import argparse
import struct
import sys

import numpy as np
import torch

from model import RussianDraughtsNet
from model_io import load_rdnn, network_for_file
from torch_dataset import decode_move

MAX_BATCH = 256
# Must match DEFAULT_MOVE_BUFFER_CAPACITY. Check before decoding/allocating.
MAX_MOVES_PER_STATE = 256


def read_exact(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("truncated inference request")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    net = network_for_file(args.model)
    meta = load_rdnn(net, args.model)
    device = torch.device(args.device)
    net.to(device).eval()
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
            states = np.empty((n, 41, 8, 8), dtype=np.float32)
            decoded, owners, counts = [], [], []
            for lane in range(n):
                count, side = struct.unpack("<IB", read_exact(src, 5))
                if count > MAX_MOVES_PER_STATE or side > 1:
                    raise ValueError("invalid move count or side")
                states[lane] = np.frombuffer(read_exact(src, 41*64*4), dtype="<f4").reshape(41,8,8)
                raw = np.frombuffer(read_exact(src, count*8), dtype="<u8")
                decoded.extend(decode_move(int(m), side) for m in raw)
                counts.append(count)
                owners.extend([lane]*count)
            if decoded:
                fr, to, mask, features = (np.asarray(x) for x in zip(*decoded))
            else:
                fr = to = np.empty(0, dtype=np.int64)
                mask, features = np.empty((0,32), np.float32), np.empty((0,8), np.float32)
            inputs = [torch.as_tensor(x, device=device) for x in
                      (states, np.asarray(owners, dtype=np.int64), fr, to, mask, features)]
            wdl, logits = net(*inputs)
            wdl = wdl.softmax(1).cpu().numpy()
            # Stable segmented softmax on CPU after one D2H transfer.
            policy = logits.cpu().numpy()
            start = 0
            for count in counts:
                if count:
                    p = policy[start:start+count]
                    p[:] = np.exp(p - p.max())
                    p[:] /= p.sum()
                start += count
            dst.write(wdl.astype("<f4", copy=False).tobytes())
            dst.write(policy.astype("<f4", copy=False).tobytes())
            dst.flush()


if __name__ == "__main__":
    main()
