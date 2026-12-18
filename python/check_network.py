"""Cross-check nn_smoke and measure A2 on repeated initial positions."""
import argparse
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from model import RussianDraughtsNet
from model_io import load_rdnn
from torch_dataset import decode_move, encode_state

parser = argparse.ArgumentParser()
parser.add_argument("reference")
parser.add_argument("--gpu", action="store_true")
args = parser.parse_args()
ref = Path(args.reference).read_text()
raw = re.findall(r"raw=(0x[0-9a-fA-F]+).*?prior=([0-9.]+)", ref)
if len(raw) != 7:
    raise SystemExit("Expected 7 initial moves")
wdl = [float(v) for v in re.search(r"W/D/L\s*:\s*([0-9. ]+)", ref)[1].split()]
moves = [decode_move(int(m, 16), 0) for m, _ in raw]
state = encode_state(SimpleNamespace(history=[0xfff | (0xfff00000 << 32)],
    history_len=1, current_repetitions=1, reversible_len=1,
    material_unchanged_plies=0, king_only_plies=0, three_vs_one_moves=0,
    big_road_chase_moves=0, three_vs_one_side=0, big_road_chaser=0))
net = RussianDraughtsNet()
load_rdnn(net, Path(__file__).resolve().parents[1] / "models/bootstrap_a2_v1.rdnn")
device = "cuda" if args.gpu else "cpu"
if args.gpu:
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
net.to(device).eval()


def batch(n):
    columns = [torch.as_tensor(np.asarray(col), device=device) for col in zip(*moves)]
    return (state.to(device).repeat(n, 1, 1, 1),
            torch.arange(n, device=device).repeat_interleave(7),
            *(x.repeat(n, *([1] * (x.ndim - 1))) for x in columns))


with torch.no_grad():
    v, p = net(*batch(1))
    for logits, target in [(v[0], wdl), (p, [float(x) for _, x in raw])]:
        torch.testing.assert_close(logits.softmax(0).cpu(), torch.tensor(target), atol=2e-5, rtol=0)
    print("Rust/PyTorch WDL + policy OK")
    if args.gpu:
        for n in (32, 64, 128, 256, 512):
            data = batch(n)
            for _ in range(5):
                net(*data)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(50):
                net(*data)
            torch.cuda.synchronize()
            print(json.dumps(dict(batch=n, positions_per_second=50*n/(time.perf_counter()-start))))
if args.gpu:
    net.train()
    v, p = net(*batch(32))
    loss = -v.log_softmax(1)[:, 0].mean() - p.view(32, 7).log_softmax(1)[:, 0].mean()
    loss.backward()
    if not all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters()):
        raise SystemExit("Invalid gradients")
    print("CUDA backward OK")
