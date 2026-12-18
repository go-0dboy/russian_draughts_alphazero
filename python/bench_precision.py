"""Resident P100 precision/layout experiment; no checkpoint or replay publication.

This isolates actual model computations from loader/IPC. Passing a numeric
guard is necessary, not sufficient, for accepting FP16 in MCTS/training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model_io import network_for_file, load_rdnn
from policy_normalization import normalize_segmented
from replay_split import split_shards
from replay_legal import validate_replay
from torch_dataset import MixedReplayDataset, collate_training_vector
from train import expand_inputs, shard_info, replay_manifest, move_batch, policy_loss, value_classes

MODES = ("fp32-nchw", "fp32-nhwc", "amp-nchw", "amp-nhwc")
LIMITS = dict(wdl_max_abs=0.005, policy_max_abs=0.005, policy_mean_kl=0.001,
              clear_top1_margin=0.02, grad_relative_l2=0.02, loss_abs=0.01)


def make_batches(info, indices, batch_size, device):
    ds = MixedReplayDataset([(x[0], x[1]) for x in info], prevalidated=True,
                            max_open_shards=32, batch_state=True)
    out = []
    try:
        for i in range(0, len(indices), batch_size):
            b = collate_training_vector([ds[j] for j in indices[i:i+batch_size]])
            counts = np.bincount(b["owners"].numpy(), minlength=len(b["states"]))
            out.append((move_batch(b, device), counts))
    finally:
        ds.close()
    return out


def configure(model, mode, device):
    if mode not in MODES or (mode.startswith("amp-") and device.type != "cuda"):
        raise ValueError(f"unsupported precision/layout {mode} on {device}")
    return model.to(device, memory_format=torch.channels_last if mode.endswith("nhwc") else torch.contiguous_format)


def forward(model, tensors, mode):
    states, _, owners, fr, to, cap, meta, _, _ = tensors
    if mode.endswith("nhwc"):
        states = states.contiguous(memory_format=torch.channels_last)
    with torch.autocast(device_type=states.device.type, dtype=torch.float16,
                        enabled=mode.startswith("amp-")):
        wdl, logits = model(states, owners, fr, to, cap, meta)
    # Keep probability normalization and all loss arithmetic in FP32.
    return wdl.float(), logits.float()


def losses(model, tensors, mode):
    wdl, logits = forward(model, tensors, mode)
    values, owners, visits, valid = tensors[1], tensors[2], tensors[7], tensors[8]
    return F.cross_entropy(wdl, value_classes(values)), policy_loss(logits, visits, owners, valid)


def probe(model, batches, mode):
    model.eval()
    wdls, policies = [], []
    with torch.inference_mode():
        for tensors, counts in batches:
            wdl, logits = forward(model, tensors, mode)
            w = wdl.softmax(1).cpu().numpy()
            p = logits.cpu().numpy().copy()
            normalize_segmented(p, counts)
            if not np.isfinite(w).all() or not np.isfinite(p).all():
                raise RuntimeError("nonfinite probabilities")
            wdls.append(w)
            policies.append(p)
    result = dict(wdl=np.concatenate(wdls), policy=np.concatenate(policies),
                  counts=np.concatenate([c for _, c in batches]))
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        v, p = losses(model, batches[0][0], mode)
        loss = v+p
        # Compare unscaled gradients on the identical first batch. Scale only
        # FP16 backward to avoid interpreting preventable underflow as drift.
        scale = 1024.0 if mode.startswith("amp-") else 1.0
        (loss*scale).backward()
        grads = torch.cat([(q.grad.detach().float()/scale).flatten().cpu() for q in model.parameters()])
        if not torch.isfinite(grads).all() or not torch.isfinite(loss):
            raise RuntimeError("nonfinite gradient or loss")
        result.update(gradients=grads, loss=float(loss.detach()))
    except RuntimeError as err:
        if mode == "fp32-nchw":
            raise
        result["gradient_error"] = str(err)
    finally:
        model.zero_grad(set_to_none=True)
    return result


def drift(ref, other):
    dw = np.abs(ref["wdl"]-other["wdl"])
    dp = np.abs(ref["policy"]-other["policy"])
    start = flips = clear_flips = clear_count = groups = 0
    kls = []
    for count in ref["counts"]:
        end = start+int(count)
        if count:
            a = ref["policy"][start:end]
            b = other["policy"][start:end]
            kls.append(float(np.sum(a*np.log(np.maximum(a, 1e-30)/np.maximum(b, 1e-30)))))
            groups += 1
            if count > 1:
                margin = float(np.sort(a)[-1]-np.sort(a)[-2])
                different = int(np.argmax(a) != np.argmax(b))
                flips += different
                if margin >= LIMITS["clear_top1_margin"]:
                    clear_count += 1
                    clear_flips += different
        start = end
    result = dict(wdl_max_abs=float(dw.max()), wdl_p99_abs=float(np.percentile(dw,99)),
                  policy_max_abs=float(dp.max()) if dp.size else 0.0,
                  policy_p99_abs=float(np.percentile(dp,99)) if dp.size else 0.0,
                  policy_mean_kl=float(np.mean(kls)) if kls else 0.0,
                  policy_groups=groups, top1_flips=flips, clear_top1_count=clear_count,
                  clear_top1_flips=clear_flips)
    result["inference_guard"] = bool(
        result["wdl_max_abs"] <= LIMITS["wdl_max_abs"] and
        result["policy_max_abs"] <= LIMITS["policy_max_abs"] and
        result["policy_mean_kl"] <= LIMITS["policy_mean_kl"] and clear_flips == 0)
    if "gradient_error" in other:
        result.update(training_guard=False, gradient_error=other["gradient_error"])
    else:
        relative = float(torch.linalg.vector_norm(ref["gradients"]-other["gradients"])
                         / torch.linalg.vector_norm(ref["gradients"]).clamp_min(1e-12))
        loss_abs = abs(ref["loss"]-other["loss"])
        result.update(grad_relative_l2=relative, loss_abs=loss_abs,
                      training_guard=bool(relative <= LIMITS["grad_relative_l2"] and loss_abs <= LIMITS["loss_abs"]))
    return result


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device, batches, fn, steps, warmup):
    for i in range(warmup):
        fn(batches[i % len(batches)][0])
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    out = None
    samples = 0
    for i in range(steps):
        tensors = batches[(i+warmup) % len(batches)][0]
        out = fn(tensors)
        samples += len(tensors[0])
    sync(device)
    elapsed = time.perf_counter()-start
    if not all(torch.isfinite(t).all().item() for t in out):
        raise RuntimeError("nonfinite timed output")
    row = dict(seconds=elapsed, samples=samples, samples_sec=samples/elapsed)
    if device.type == "cuda":
        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return row


def fresh(path, mode, device):
    model = network_for_file(path)
    load_rdnn(model, path)
    return configure(model, mode, device)


def run_mode(args, batches, mode, reference):
    device = torch.device(args.device)
    model = fresh(args.model, mode, device)
    current = probe(model, batches, mode)
    row = dict(mode=mode, parity=drift(reference, current))
    del current
    model.eval()
    def infer(x):
        wdl, logits = forward(model, x, mode)
        return wdl.softmax(1), logits
    with torch.inference_mode():
        # Keep autocast's weight cache live through repeated inference calls,
        # as in an inference server. Nested forward uses the same dtype.
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=mode.startswith("amp-")):
            row["inference"] = timed(device, batches,
                                     infer,
                                     args.inference_steps, args.warmup)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=mode.startswith("amp-"), init_scale=1024.0)
    def step(x):
        optimizer.zero_grad(set_to_none=True)
        v, p = losses(model,x,mode)
        loss = v+p
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # Overflow/nonfinite gradients reject the mode instead of silently
        # counting skipped optimizer steps as fast training.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        # Synchronize equivalent scalar metrics to production train.py.
        int(x[8].sum().item())
        float(v.detach())
        float(p.detach())
        return (v.detach(),p.detach())
    try:
        training = timed(device,batches,step,args.training_steps,args.warmup)
        if not all(torch.isfinite(q).all().item() for q in model.parameters()):
            raise RuntimeError("nonfinite trained weights")
        training["loss_scale"] = scaler.get_scale()
        row["training"] = training
    except RuntimeError as err:
        if mode == "fp32-nchw":
            raise
        row["training_error"] = str(err)
    return row


def run_seed(args, batches, modes, seed):
    device = torch.device(args.device)
    ref_model = fresh(args.model, "fp32-nchw", device)
    ref = probe(ref_model, batches, "fp32-nchw")
    del ref_model
    results = []
    for mode in modes:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        row = dict(seed=seed, mode=mode)
        try:
            row.update(run_mode(args, batches, mode, ref))
        except RuntimeError as err:
            if mode == "fp32-nchw":
                raise
            row["error"] = str(err)
        results.append(row)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", nargs="+")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--inference-steps", type=int, default=120)
    p.add_argument("--training-steps", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261233)
    args = p.parse_args()
    if min(args.batch_size,args.batches,args.warmup,args.inference_steps,args.training_steps,args.repeats) <= 0:
        p.error("all counts must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(1)
    # Keep algorithm selection fixed for this experiment; autotuning is a
    # separate factor, not silently enabled for one layout.
    torch.backends.cudnn.benchmark = False
    paths = expand_inputs(args.replay)
    validate_replay(paths)
    info = shard_info(paths,0,0)
    train, val = split_shards(info,0.10,20260922)
    n = sum(x[1] for x in train)
    need = args.batch_size*args.batches
    if need > n or not val:
        raise RuntimeError("insufficient train/validation replay")
    modes = list(MODES if device.type == "cuda" else MODES[:2])
    report = dict(config=dict(batch_size=args.batch_size,resident_batches=args.batches,
                              inference_steps=args.inference_steps,training_steps=args.training_steps,
                              warmup=args.warmup,device=str(device),torch_version=torch.__version__,
                              gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                              model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                              replay_sha256=hashlib.sha256(json.dumps(replay_manifest(info)).encode()).hexdigest(),
                              limits=LIMITS,training_samples=n,validation_samples=sum(x[1] for x in val),
                              cudnn_benchmark=False),runs=[])
    for i in range(args.repeats):
        seed = args.seed+i
        draws = torch.randperm(n,generator=torch.Generator().manual_seed(seed))[:need]
        batches = make_batches(train,draws.tolist(),args.batch_size,device)
        order = modes[i%len(modes):]+modes[:i%len(modes)]
        for row in run_seed(args,batches,order,seed):
            row["indices_sha256"] = hashlib.sha256(draws.numpy().tobytes()).hexdigest()
            report["runs"].append(row)
            print(json.dumps(row),flush=True)
            args.output.write_text(json.dumps(report,indent=2)+"\n")
        del batches
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
