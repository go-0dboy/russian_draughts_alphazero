"""Isolated replay-plane and DataLoader 2x2 experiment. Never exports a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from model_io import network_for_file, load_rdnn
from replay_split import split_shards
from replay_legal import validate_replay
from torch_dataset import MixedReplayDataset, collate_training, collate_training_vector
from train import expand_inputs, shard_info, replay_manifest, move_batch, policy_loss, value_classes


def dataset(info, vector):
    return MixedReplayDataset([(x[0], x[1]) for x in info], prevalidated=True,
                              max_open_shards=32, batch_state=vector)


def assert_batch_parity(info, indices, batch_size):
    scalar, vector = dataset(info, False), dataset(info, True)
    try:
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start+batch_size]
            a = collate_training([scalar[i] for i in ids])
            b = collate_training_vector([vector[i] for i in ids])
            for key in a:
                if isinstance(a[key], torch.Tensor):
                    if not torch.equal(a[key], b[key]):
                        raise AssertionError(f"real replay batch differs: {key}")
                elif a[key] != b[key]:
                    raise AssertionError(f"real replay metadata differs: {key}")
    finally:
        scalar.close()
        vector.close()


def run(args, info, indices, mode, workers, seed):
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    torch.manual_seed(seed)
    ds = dataset(info, mode == "vector")
    loader = DataLoader(Subset(ds, indices), batch_size=args.batch_size, shuffle=False,
                        num_workers=workers, pin_memory=cuda,
                        collate_fn=collate_training_vector if mode == "vector" else collate_training,
                        generator=torch.Generator().manual_seed(seed))
    model = network_for_file(args.model)
    load_rdnn(model, args.model)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    it = None
    def step(batch):
        # Same loss, clipping, checks, optimizer and metrics as train.py.
        states, values, owners, fr, to, cap, meta, visits, valid = move_batch(batch, device)
        out, logits = model(states, owners, fr, to, cap, meta)
        vloss = F.cross_entropy(out, value_classes(values))
        ploss = policy_loss(logits, visits, owners, valid)
        loss = vloss + ploss
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        n = len(values)
        npolicy = int(valid.sum().item())
        return n, npolicy, float(vloss.detach()), float(ploss.detach())

    try:
        sync()
        start = time.perf_counter()
        it = iter(loader)
        for _ in range(args.warmup):
            step(next(it))
        sync()
        warmup_seconds = time.perf_counter() - start
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        count = policy_count = 0
        value_loss = pol_loss = wait = compute = 0.0
        start = time.perf_counter()
        for _ in range(args.steps):
            t = time.perf_counter()
            batch = next(it)
            t1 = time.perf_counter()
            n, npol, vl, pl = step(batch)
            sync()
            t2 = time.perf_counter()
            wait += t1-t
            compute += t2-t1
            count += n
            policy_count += npol
            value_loss += vl*n
            pol_loss += pl*npol
        seconds = time.perf_counter()-start
        if count != args.steps * args.batch_size:
            raise RuntimeError("incomplete timed training")
        row = dict(seed=seed, codec=mode, workers=workers, steps=args.steps,
                   samples=count, seconds=seconds, samples_sec=count/seconds,
                   loader_wait_seconds=wait, train_step_seconds=compute,
                   startup_warmup_seconds=warmup_seconds,
                   value_loss=value_loss/count, policy_loss=pol_loss/max(1, policy_count),
                   policy_samples=policy_count,
                   indices_sha256=hashlib.sha256(torch.tensor(indices, dtype=torch.int64).numpy().tobytes()).hexdigest())
        if cuda:
            row["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            row["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        return row
    finally:
        # Shut down iterator and DataLoader workers before opening the next mode.
        del it, loader
        ds.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", nargs="+")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--torch-threads", type=int, default=1)
    args = p.parse_args()
    if min(args.batch_size, args.steps, args.warmup, args.workers, args.repeats, args.torch_threads) <= 0:
        p.error("all counts must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    torch.set_num_threads(args.torch_threads)
    t = time.perf_counter()
    paths = expand_inputs(args.replay)
    validate_replay(paths)
    info = shard_info(paths, 0, 0)
    train_info, val_info = split_shards(info, 0.10, 20260922)
    if not train_info or not val_info:
        raise RuntimeError("need a real train/validation split")
    count = sum(x[1] for x in train_info)
    need = (args.steps+args.warmup)*args.batch_size
    if need > count:
        raise RuntimeError(f"training samples {count} < required {need}; reduce --steps")
    result = dict(config=dict(batch_size=args.batch_size, warmup_steps=args.warmup,
                              timed_steps=args.steps, workers=args.workers, torch_threads=args.torch_threads,
                              train_shards=len(train_info), val_shards=len(val_info), train_samples=count,
                              val_samples=sum(x[1] for x in val_info), device=args.device,
                              torch_version=torch.__version__, preflight_seconds=time.perf_counter()-t,
                              model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                              replay_sha256=hashlib.sha256(json.dumps(replay_manifest(info)).encode()).hexdigest()),
                  runs=[])
    if args.device.startswith("cuda"):
        result["config"]["gpu"] = torch.cuda.get_device_name(torch.device(args.device))
    modes = [("scalar", 0), ("vector", 0), ("scalar", args.workers), ("vector", args.workers)]
    for i in range(args.repeats):
        seed = args.seed+i
        indices = torch.randperm(count, generator=torch.Generator().manual_seed(seed))[:need].tolist()
        assert_batch_parity(train_info, indices[:min(2*args.batch_size, need)], args.batch_size)
        # Rotation avoids always presenting one mode first to the host page cache.
        order = modes[i % 4:] + modes[:i % 4]
        if i % 2:
            order.reverse()
        for mode, workers in order:
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
            row = run(args, train_info, indices, mode, workers, seed)
            if not all(math.isfinite(row[k]) for k in ("value_loss", "policy_loss", "samples_sec")):
                raise RuntimeError("non-finite benchmark result")
            result["runs"].append(row)
            print(json.dumps(row), flush=True)
            args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
