from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataset_format import HEADER_SIZE
from replay_split import window, split_shards, shard_identity, identity_text
import math
import os
import random
import uuid
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler
from training_budget import plan

from dataset_format import TrainingShard
from torch_dataset import MixedReplayDataset, collate_training, collate_training_vector
from model import RussianDraughtsNet, initialize_bootstrap, from_parameters, grow_network
from model_io import network_for_file, MODEL_FAMILY, export_rdnn, load_rdnn
from project_version import print_banner
from checkpoint_guard import restore_adamw, validate_model_state
from durable_io import atomic_write
from replay_legal import validate_replay

CHECKPOINT_FORMAT = 2
SPLIT_SCHEMA = "trajectory-blake2-v3"


def policy_loss(logits, visits, owners, policy_valid):
    """Segmented cross entropy over ragged legal-move lists."""
    sample_count = int(policy_valid.numel())
    if logits.numel() == 0 or sample_count == 0:
        return logits.sum() * 0.0

    sums = torch.zeros(sample_count, dtype=visits.dtype, device=visits.device)
    sums.scatter_add_(0, owners, visits)
    target = visits / sums.index_select(0, owners).clamp_min(1.0)

    maxima = torch.full(
        (sample_count,), -torch.inf, dtype=logits.dtype, device=logits.device
    )
    maxima.scatter_reduce_(0, owners, logits.detach(), reduce="amax", include_self=True)
    shifted = logits - maxima.index_select(0, owners)
    exp_sums = torch.zeros(sample_count, dtype=logits.dtype, device=logits.device)
    exp_sums.scatter_add_(0, owners, shifted.exp())
    log_probs = shifted - exp_sums.index_select(0, owners).clamp_min(1.0e-30).log()

    per_sample = torch.zeros(sample_count, dtype=logits.dtype, device=logits.device)
    per_sample.scatter_add_(0, owners, -(target * log_probs))
    valid = policy_valid & (sums > 0)
    denom = valid.to(logits.dtype).sum().clamp_min(1.0)
    return (per_sample * valid.to(logits.dtype)).sum() / denom


def value_classes(values):
    return torch.where(values > 0, 0, torch.where(values == 0, 1, 2))


def expand_inputs(items):
    paths = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths.extend(p.rglob("*.rdz"))
        else:
            paths.append(p)
    unique = sorted({p.resolve() for p in paths})
    if not unique:
        raise SystemExit("no .rdz shards found")
    return unique


def shard_info(paths, min_source_version: int, replay_window_shards: int):
    info = []
    for p in paths:
        path = Path(p)
        # Full CRC + semantic preflight happens exactly once here.
        with TrainingShard(path) as shard:
            if shard.header.model_version < min_source_version:
                continue
            if not len(shard) or shard.has_unfinished:
                raise ValueError(f"empty or unfinished replay: {path}")
            info.append((
                path,
                shard.header.sample_count,
                shard.header.policy_count,
                shard.header.model_family,
                shard.header.model_version,
                shard.header.payload_crc32,
                hashlib.sha256(shard._mmap[HEADER_SIZE:]).hexdigest(),
                shard.trajectory_sha256,
            ))
    if not info:
        raise SystemExit("no replay shards remain after filtering")
    families = {x[3] for x in info}
    if len(families) != 1:
        raise SystemExit(f"mixed model families in replay input: {sorted(families)}")

    if families != {MODEL_FAMILY}:
        raise SystemExit("unsupported replay model family")
    return window(info, replay_window_shards)


def replay_manifest(info):
    return tuple(sorted(identity_text(shard_identity(x)) for x in info))


def split_manifest(info):
    return tuple(identity_text(shard_identity(x)) for x in info)


def make_dataset(info, max_open_shards, *, batch_state=True):
    entries = [(x[0], x[1]) for x in info]
    return MixedReplayDataset(
        entries,
        require_final_value=True,
        max_open_shards=max_open_shards,
        prevalidated=True,
        batch_state=batch_state,
    )


def make_loader(ds, batch_size, shuffle, seed, num_workers=0, pin_memory=False, samples=None):
    if len(ds) == 0:
        return None
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = None
    if samples is not None:
        sampler = RandomSampler(ds, replacement=False, num_samples=samples, generator=generator)
        shuffle = False
    return DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler, shuffle=shuffle,
        generator=generator if shuffle or sampler is not None else None,
        collate_fn=collate_training_vector if getattr(ds, "batch_state", False) else collate_training,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )


def move_batch(batch, device):
    nb = str(device).startswith("cuda")
    return (
        batch["states"].to(device, non_blocking=nb),
        batch["values"].to(device, non_blocking=nb),
        batch["owners"].to(device, non_blocking=nb),
        batch["from_sq"].to(device, non_blocking=nb),
        batch["to_sq"].to(device, non_blocking=nb),
        batch["capmask"].to(device, non_blocking=nb),
        batch["meta"].to(device, non_blocking=nb),
        batch["visits"].to(device, non_blocking=nb),
        batch["policy_valid"].to(device, non_blocking=nb),
    )


def policy_top1_counts(move_logits, visits, owners, policy_valid):
    """Device-side ragged top-1 metric; ties count correct if maxima overlap."""
    sample_count = int(policy_valid.numel())
    if sample_count == 0 or move_logits.numel() == 0:
        return 0, 0
    pred_max = torch.full(
        (sample_count,), -torch.inf, dtype=move_logits.dtype, device=move_logits.device
    )
    pred_max.scatter_reduce_(0, owners, move_logits, reduce="amax", include_self=True)
    target_max = torch.full(
        (sample_count,), -torch.inf, dtype=visits.dtype, device=visits.device
    )
    target_max.scatter_reduce_(0, owners, visits, reduce="amax", include_self=True)
    match_move = (move_logits == pred_max.index_select(0, owners)) & (
        visits == target_max.index_select(0, owners)
    )
    correct_i = torch.zeros(sample_count, dtype=torch.int64, device=move_logits.device)
    correct_i.scatter_reduce_(
        0,
        owners,
        match_move.to(torch.int64),
        reduce="amax",
        include_self=True,
    )
    valid = policy_valid & (target_max > 0)
    correct = int((correct_i.bool() & valid).sum().item())
    count = int(valid.sum().item())
    return correct, count


def evaluate(model, loader, device):
    model.eval()
    value_loss_sum = 0.0
    policy_loss_sum = 0.0
    total_samples = total_value_correct = 0
    policy_correct = policy_count = 0
    with torch.no_grad():
        for batch in loader:
            states, values, owners, from_sq, to_sq, capmask, meta, visits, policy_valid = move_batch(batch, device)
            targets = value_classes(values)
            wdl_logits, move_logits = model(states, owners, from_sq, to_sq, capmask, meta)
            vloss = F.cross_entropy(wdl_logits, targets)
            ploss = policy_loss(move_logits, visits, owners, policy_valid)

            nvalue = int(values.numel())
            npolicy = int(policy_valid.sum().item())
            value_loss_sum += float(vloss) * nvalue
            policy_loss_sum += float(ploss) * npolicy
            total_samples += nvalue
            total_value_correct += int((wdl_logits.argmax(dim=1) == targets).sum().item())
            pc, pn = policy_top1_counts(move_logits, visits, owners, policy_valid)
            policy_correct += pc
            policy_count += pn

    if total_samples == 0:
        return None
    value_mean = value_loss_sum / total_samples
    policy_mean = policy_loss_sum / max(1, policy_count)
    return {
        "loss": value_mean + policy_mean,
        "value_loss": value_mean,
        "policy_loss": policy_mean,
        "value_acc": total_value_correct / total_samples,
        "policy_top1": policy_correct / max(1, policy_count),
        "samples": total_samples,
        "policy_samples": policy_count,
    }


def cpu_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def atomic_torch_save(obj, path: str | Path):
    atomic_write(path, lambda temp: torch.save(obj, temp))


def checkpoint_common(
    *,
    run_id,
    parent_run_id,
    model,
    optimizer,
    epoch,
    model_family,
    model_version,
    parent_model_version,
    seed,
    versions,
    manifest,
    train_manifest,
    val_manifest,
    best_metric,
    best_epoch,
    best_model,
    split_seed,
):
    return {
        "checkpoint_format": CHECKPOINT_FORMAT,
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "model": cpu_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "model_family": int(model_family),
        "model_version": int(model_version),
        "parent_model_version": int(parent_model_version),
        "seed": int(seed),
        "source_versions": list(versions),
        "replay_manifest": tuple(manifest),
        "train_manifest": tuple(train_manifest),
        "val_manifest": tuple(val_manifest),
        "split_schema": SPLIT_SCHEMA,
        "split_seed": int(split_seed),
        "best_metric": float(best_metric),
        "best_epoch": int(best_epoch),
        # The latest checkpoint contains the authoritative best weights too.
        "best_model": best_model,
    }


def validate_resume_replay(obj, manifest, train_manifest, val_manifest, split_seed):
    if int(obj.get("checkpoint_format", 0)) < CHECKPOINT_FORMAT:
        raise SystemExit("Legacy checkpoint lacks a verified split. Use --init-rdnn for a new run.")
    if obj.get("split_schema") != SPLIT_SCHEMA or int(obj.get("split_seed", -1)) != int(split_seed):
        raise SystemExit("resume checkpoint uses a different replay split schema/seed")
    checks = (
        ("replay", tuple(obj.get("replay_manifest", ())), tuple(manifest)),
        ("train", tuple(obj.get("train_manifest", ())), tuple(train_manifest)),
        ("validation", tuple(obj.get("val_manifest", ())), tuple(val_manifest)),
    )
    for name, old, new in checks:
        if old != new:
            raise SystemExit(
                f"resume {name} shard set differs from checkpoint; exact resume would leak/change data"
            )


def validate_best_checkpoint(obj, run_id, model_version, best_epoch):
    return (
        isinstance(obj, dict)
        and obj.get("checkpoint_kind") == "best"
        and obj.get("run_id") == run_id
        and int(obj.get("model_version", -1)) == int(model_version)
        and int(obj.get("epoch", -1)) == int(best_epoch)
    )


def main():
    print_banner("trainer")
    ap = argparse.ArgumentParser(description="Train Network N+1 from a bounded mixed replay window.")
    ap.add_argument("dataset", nargs="+", help="one or more immutable .rdz shards/directories")
    ap.add_argument("--replay-ratio", type=float, help="samples per fresh training position")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=20260922)
    ap.add_argument("--seed", type=int, default=20260922)
    ap.add_argument("--init-rdnn", help="parent .rdnn; starts fresh optimizer state")
    ap.add_argument("--resume", help="resume interrupted training of the SAME target version")
    ap.add_argument("--continue-checkpoint", help="start next generation from prior checkpoint, preserving AdamW state")
    ap.add_argument("--checkpoint", default="model.pt")
    ap.add_argument("--export-rdnn", default="model_next.rdnn")
    ap.add_argument("--model-version", type=int, required=True)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--replay-window-shards", type=int, default=0)
    ap.add_argument("--min-source-version", type=int, default=0)
    ap.add_argument("--replay-codec", choices=["scalar", "vector"], default="vector")
    ap.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: CUDA 4, CPU 0)")
    ap.add_argument("--torch-threads", type=int, default=None, help="main PyTorch CPU threads (default: CUDA 1, CPU unchanged)")
    ap.add_argument("--max-open-shards", type=int, default=32, help="mmap/FD LRU size per Dataset process")
    ap.add_argument("--best-checkpoint", help="best validation checkpoint; default: <checkpoint>.best.pt")
    ap.add_argument("--architecture", choices=["auto", "4x64", "6x64", "10x128", "15x128"], default="auto")
    ap.add_argument("--prior-games", type=Path, help="trajectory hashes excluded from validation")
    args = ap.parse_args()
    cuda = str(args.device).startswith("cuda")
    if args.num_workers is None:
        args.num_workers = 4 if cuda else 0
    if args.torch_threads is None and cuda:
        args.torch_threads = 1
    if args.num_workers < 0 or (args.torch_threads is not None and args.torch_threads <= 0):
        ap.error("invalid DataLoader workers or PyTorch thread count")
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)

    checkpoint_path = Path(args.checkpoint)
    best_checkpoint = Path(args.best_checkpoint) if args.best_checkpoint else checkpoint_path.with_name(
        checkpoint_path.stem + ".best" + checkpoint_path.suffix
    )

    if (not all(math.isfinite(x) for x in (args.lr, args.weight_decay, args.grad_clip))
            or args.weight_decay < 0 or args.grad_clip <= 0):
        raise SystemExit("invalid optimizer hyperparameters")
    if args.epochs <= 0 or args.batch_size <= 0 or args.lr <= 0 or args.model_version <= 0:
        raise SystemExit("epochs, batch-size, lr and model-version must be positive")
    if args.max_open_shards <= 0:
        raise SystemExit("--max-open-shards must be positive")
    if not 0.0 <= args.val_fraction < 1.0:
        raise SystemExit("--val-fraction must be in [0,1)")
    init_count = sum(bool(x) for x in (args.resume, args.init_rdnn, args.continue_checkpoint))
    if init_count > 1:
        raise SystemExit("use only one of --resume, --continue-checkpoint, --init-rdnn")

    replay_paths = expand_inputs(args.dataset)
    validate_replay(replay_paths)
    info = shard_info(replay_paths, args.min_source_version, args.replay_window_shards)
    prior = set(json.loads(args.prior_games.read_text())) if args.prior_games else set()
    train_info, val_info = split_shards(info, args.val_fraction, args.split_seed, prior)
    print("prior games excluded from validation", len(info)-len(train_info)-len(val_info))
    if not train_info or (args.val_fraction and not val_info):
        raise SystemExit("Empty train/validation partition. Add more games or explicitly use --val-fraction 0 for smoke tests.")
    versions = sorted({x[4] for x in info})
    total_samples = sum(x[1] for x in info)
    total_policies = sum(x[2] for x in info)
    manifest = replay_manifest(info)
    train_manifest = split_manifest(train_info)
    val_manifest = split_manifest(val_info)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    source_path = args.resume or args.continue_checkpoint
    if source_path:
        obj = torch.load(source_path, map_location=args.device, weights_only=False)
        model = from_parameters(obj["model"])
    elif args.init_rdnn:
        model = network_for_file(args.init_rdnn)
    else:
        model = RussianDraughtsNet(blocks=4) if args.architecture == "4x64" else RussianDraughtsNet()
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_epoch = 0
    parent_family = MODEL_FAMILY
    parent_version = 0
    best_metric = math.inf
    best_epoch = 0
    best_model_state = None
    run_id = uuid.uuid4().hex
    parent_run_id = None

    if args.resume or args.continue_checkpoint:
        if not isinstance(obj, dict) or "model" not in obj:
            raise SystemExit("checkpoint missing model state")
        model.load_state_dict(obj["model"])
        validate_model_state(model)
        restore_adamw(optimizer, obj["optimizer"], lr=args.lr,
                      weight_decay=args.weight_decay, resume=bool(args.resume))
        checkpoint_version = int(obj.get("model_version", 0))
        parent_family = int(obj.get("model_family", MODEL_FAMILY))
        if args.resume:
            if checkpoint_version != args.model_version:
                raise SystemExit(
                    f"resume checkpoint targets model version {checkpoint_version}, "
                    f"but --model-version is {args.model_version}"
                )
            start_epoch = int(obj.get("epoch", 0))
            parent_version = int(obj.get("parent_model_version", 0))
            best_metric = float(obj.get("best_metric", math.inf))
            best_epoch = int(obj.get("best_epoch", 0))
            run_id = str(obj.get("run_id") or run_id)
            parent_run_id = obj.get("parent_run_id")
            if obj.get("seed") != args.seed:
                raise SystemExit("resume training seed mismatch")
            validate_resume_replay(obj, manifest, train_manifest, val_manifest, args.split_seed)
            if "best_model" in obj:
                best_model_state = obj["best_model"]
            else:
                print("WARNING: legacy resume checkpoint lost embedded best weights; current weights become best fallback")
                best_model_state = cpu_state_dict(model)
                best_metric = math.inf
                best_epoch = start_epoch
            print(f"resume checkpoint : {source_path} at epoch {start_epoch}, run={run_id}")
        else:
            parent_version = checkpoint_version
            parent_run_id = obj.get("run_id")
            start_epoch = 0
            print(f"continue optimizer : {source_path} (parent v{parent_version})")
    elif args.init_rdnn:
        meta = load_rdnn(model, args.init_rdnn)
        parent_family = meta.model_family
        parent_version = meta.model_version
        print(f"init network      : {args.init_rdnn} ({parent_family:#018x}/{parent_version})")
    else:
        initialize_bootstrap(model, args.seed)
        print("init network      : deterministic bootstrap initialization")

    architecture = f"{len(model.blocks)}x{model.channels}"
    if args.architecture not in ("auto", architecture):
        if args.resume:
            raise ValueError("cannot resize during resume")
        model = grow_network(model, *map(int, args.architecture.split("x")))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        print(f"expanded {architecture} -> {args.architecture}, AdamW restarted")
        architecture = args.architecture
    print("architecture      :", architecture)
    if parent_family != MODEL_FAMILY:
        raise SystemExit(f"unsupported parent model family {parent_family:#x}")
    if args.model_version <= parent_version:
        raise SystemExit(f"new model-version {args.model_version} must exceed parent version {parent_version}")

    print(f"training run      : {run_id}")
    print(f"replay shards     : {len(info)} (train={len(train_info)}, val={len(val_info)})")
    print(f"replay samples    : {total_samples}")
    print(f"replay policies   : {total_policies}")
    print(f"source versions   : {versions}")
    print(f"replay mmap cache : {args.max_open_shards} shard(s)/dataset process")
    print(f"device            : {args.device}")
    loader_config = dict(codec=args.replay_codec, workers=args.num_workers,
                         torch_threads=torch.get_num_threads())
    print("replay loader     :", loader_config)

    budget = None
    if args.replay_ratio is not None:
        if args.epochs != 1 or args.resume or not parent_version:
            raise ValueError("budgeted update requires a parent, one epoch and no --resume")
        budget = plan(train_info, parent_version, args.replay_ratio, args.batch_size)
        print("Бюджет обучения", budget, flush=True)
    train_ds = make_dataset(train_info, args.max_open_shards, batch_state=args.replay_codec == "vector")
    if len(train_ds) == 0:
        train_ds.close()
        raise RuntimeError("no completed samples available for training")
    val_ds = make_dataset(val_info, args.max_open_shards, batch_state=args.replay_codec == "vector") if val_info else None
    pin_memory = str(args.device).startswith("cuda")

    try:
        for local_epoch in range(args.epochs):
            epoch = start_epoch + local_epoch + 1
            model.train()
            train_loader = make_loader(
                train_ds,
                args.batch_size,
                True,
                args.seed + epoch,
                args.num_workers,
                pin_memory,
                samples=budget["samples"] if budget else None,
            )
            value_loss_sum = 0.0
            policy_loss_sum = 0.0
            value_samples = 0
            policy_samples = 0
            steps = 0

            for batch in train_loader:
                states, values, owners, from_sq, to_sq, capmask, meta, visits, policy_valid = move_batch(batch, args.device)
                targets = value_classes(values)
                wdl_logits, move_logits = model(states, owners, from_sq, to_sq, capmask, meta)
                vloss = F.cross_entropy(wdl_logits, targets)
                ploss = policy_loss(move_logits, visits, owners, policy_valid)
                loss = vloss + ploss
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                optimizer.step()

                nv = int(states.shape[0])
                npol = int(policy_valid.sum().item())
                value_loss_sum += float(vloss.detach()) * nv
                policy_loss_sum += float(ploss.detach()) * npol
                value_samples += nv
                policy_samples += npol
                steps += 1

            if budget and (steps != budget["steps"] or value_samples != budget["samples"]):
                raise RuntimeError("training budget mismatch")
            if steps == 0 or value_samples == 0:
                raise RuntimeError("no completed samples available for training")
            train_value = value_loss_sum / value_samples
            train_policy = policy_loss_sum / max(1, policy_samples)
            train_loss = train_value + train_policy
            line = (
                f"epoch {epoch}: train loss={train_loss:.6f} "
                f"value={train_value:.6f} policy={train_policy:.6f} "
                f"steps={steps} samples={value_samples}"
            )

            metrics = None
            if val_ds is not None and len(val_ds):
                val_loader = make_loader(
                    val_ds,
                    args.batch_size,
                    False,
                    args.seed,
                    args.num_workers,
                    pin_memory,
                )
                metrics = evaluate(model, val_loader, args.device)
                if metrics:
                    line += (
                        f" | val loss={metrics['loss']:.6f} value={metrics['value_loss']:.6f} "
                        f"policy={metrics['policy_loss']:.6f} value_acc={metrics['value_acc']:.3f} "
                        f"policy_top1={metrics['policy_top1']:.3f} samples={metrics['samples']}"
                    )
            print(line)

            selection_metric = metrics["loss"] if metrics else train_loss
            if not math.isfinite(selection_metric):
                raise RuntimeError("non-finite checkpoint selection metric")
            validate_model_state(model)
            improved = selection_metric < best_metric
            if improved:
                best_metric = float(selection_metric)
                best_epoch = epoch
                best_model_state = cpu_state_dict(model)

            if best_model_state is None:
                # First resumed epoch may not improve a legacy metric. Never
                # depend on an unrelated external file in that case.
                best_model_state = cpu_state_dict(model)
                best_epoch = epoch
                best_metric = float(selection_metric)
                improved = True

            common = checkpoint_common(
                run_id=run_id,
                parent_run_id=parent_run_id,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                model_family=parent_family,
                model_version=args.model_version,
                parent_model_version=parent_version,
                seed=args.seed,
                versions=versions,
                manifest=manifest,
                train_manifest=train_manifest,
                val_manifest=val_manifest,
                best_metric=best_metric,
                best_epoch=best_epoch,
                best_model=best_model_state,
                split_seed=args.split_seed,
            )
            common["architecture"] = architecture
            common["training_budget"] = budget
            common["replay_loader"] = loader_config
            latest_obj = dict(common)
            latest_obj["checkpoint_kind"] = "latest"
            latest_obj["best_checkpoint"] = str(best_checkpoint)
            atomic_torch_save(latest_obj, checkpoint_path)

            if improved:
                best_obj = dict(common)
                best_obj["checkpoint_kind"] = "best"
                best_obj["model"] = best_model_state
                # Optimizer corresponds to this epoch because improvement is
                # captured before the next training step.
                best_obj["best_checkpoint"] = str(best_checkpoint)
                atomic_torch_save(best_obj, best_checkpoint)

    finally:
        train_ds.close()
        if val_ds is not None:
            val_ds.close()

    if best_model_state is None:
        raise RuntimeError("no best model state available after training")

    # External best checkpoint is an audited artifact, not the authority for
    # export. If it exists, verify lineage; if it is missing/stale, explicitly
    # report that the embedded authoritative best state is being used.
    best_file_status = "missing"
    if best_checkpoint.exists():
        try:
            disk_best = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
            if validate_best_checkpoint(disk_best, run_id, args.model_version, best_epoch):
                best_file_status = "verified"
            else:
                best_file_status = "STALE/FOREIGN (ignored)"
        except Exception as exc:
            best_file_status = f"unreadable (ignored: {exc})"

    model.load_state_dict(best_model_state)
    meta = export_rdnn(model, args.export_rdnn, args.model_version, parent_family)
    print(f"checkpoint last   : {checkpoint_path}")
    print(f"checkpoint best   : {best_checkpoint} ({best_file_status})")
    print(f"best epoch/metric : {best_epoch}/{best_metric:.6f}")
    print(f"export source     : embedded best weights for run {run_id}")
    print(f"exported network  : {args.export_rdnn}")
    print(f"new model         : {meta.model_family:#018x}/{meta.model_version}")
    print(f"weights/crc32     : {meta.weight_count}/{meta.payload_crc32:08x}")


if __name__ == "__main__":
    main()
