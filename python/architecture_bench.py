"""Measure resident FP32 batches from replay without updating any files."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from dataset_format import TrainingShard
from model import RussianDraughtsNet
from torch_dataset import TorchTrainingDataset, collate_training
from train import move_batch, policy_loss, value_classes

SIZES = ((6, 64), (10, 128), (15, 128))


def read_batch(root, size):
    items = []
    for path in sorted(root.rglob("*.rdz")):
        with TrainingShard(path) as shard:
            ds = TorchTrainingDataset(shard)
            items.extend(ds[i] for i in range(min(len(ds), size-len(items))))
        if len(items) == size:
            return collate_training(items)
    raise ValueError(f"only {len(items)} completed positions for batch {size}")


def measure(size, data, steps, warmup):
    states, values, owners, fr, to, mask, meta, visits, valid = data
    device = states.device
    args = states, owners, fr, to, mask, meta
    targets = value_classes(values)
    torch.manual_seed(42)
    model = RussianDraughtsNet(blocks=size[0], channels=size[1]).to(device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def timed(fn):
        for _ in range(warmup):
            fn()
        sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(steps):
            output = fn()
        sync()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        if not all(torch.isfinite(x).all().item() for x in output):
            raise RuntimeError("nonfinite benchmark output")
        return dict(positions_sec=len(states)*steps/elapsed, peak_allocated_bytes=peak)

    model.eval()
    with torch.inference_mode():
        inference = timed(lambda: model(*args))
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    def update():
        optimizer.zero_grad(set_to_none=True)
        wdl, logits = model(*args)
        loss = F.cross_entropy(wdl, targets) + policy_loss(logits, visits, owners, valid)
        loss.backward()
        optimizer.step()
        return (loss.detach(),)

    training = timed(update)
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):
        raise RuntimeError("nonfinite weights")
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                inference=inference, training=training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--production-only", action="store_true")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    a = parser.parse_args()
    if min(a.batch, a.steps, a.warmup) < 1:
        parser.error("batch, steps and warmup must be positive")
    batch = read_batch(a.replay, a.batch)
    digest = hashlib.sha256()
    for name in sorted(batch):
        x = batch[name]
        if torch.is_tensor(x):
            digest.update(name.encode())
            digest.update(x.numpy().tobytes())
    data = move_batch(batch, a.device)
    gpu = a.device == "cuda"
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    info = dict(device=torch.cuda.get_device_name() if gpu else "cpu", torch=torch.__version__,
                cuda=torch.version.cuda, batch=a.batch, steps=a.steps, warmup=a.warmup,
                moves=len(data[2]), batch_sha256=digest.hexdigest())
    for size in (SIZES[:1] if a.production_only else SIZES):
        if gpu:
            torch.cuda.empty_cache()
        try:
            result = measure(size, data, a.steps, a.warmup)
        except torch.cuda.OutOfMemoryError:
            if a.production_only:
                raise
            result = dict(error="out_of_memory")
        print(json.dumps(dict(**info, blocks=size[0], channels=size[1], **result)), flush=True)


if __name__ == "__main__":
    main()
