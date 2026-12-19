"""Replay a completed update into a fresh output directory. Never advance auto_train."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from replay_scan import scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    v = args.version
    if v < 3 or not 1 <= args.workers <= 32:
        parser.error("require version >=3 and 1..32 workers")
    home = args.data / "auto35"
    folder = home / f"v{v:06}"
    state = json.loads((folder/"generation.json").read_text())
    cfg = state["config"]
    if state["latest"] != v or cfg["bootstrap"]:
        raise ValueError("expected completed production generation")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    import torch
    import train
    from checkpoint_guard import file_sha256
    from replay_guard import fingerprint
    seconds = {}
    report = dict(version=v, device=args.device, seconds=seconds)
    def clock(name, fn, *a, **kw):
        t = time.perf_counter()
        result = fn(*a, **kw)
        seconds[name] = seconds.get(name, 0.) + time.perf_counter()-t
        return result

    seconds["imports"] = time.perf_counter()-started
    prior = home/"prior-games.json"
    reference = folder/"train.best.pt"
    parent = (home/f"v{v-1:06}"/"train.best.pt" if v > 3
              else args.data/"checkpoints/gen002.best.pt")
    if file_sha256(reference) != state["checkpoint_sha256"] or file_sha256(prior) != state["prior_sha256"]:
        raise ValueError("reference or prior games changed")
    if v > 3:
        previous = json.loads((parent.parent/"generation.json").read_text())
        if file_sha256(parent) != previous["checkpoint_sha256"]:
            raise ValueError("parent checkpoint changed")
    dirs = [args.data/p for p in state["replay"]]
    for name, path in zip(state["replay"], dirs):
        if clock("audit_only_fingerprint", fingerprint, path) != state["replay_sha256"][name]:
            raise ValueError(f"changed replay: {name}")
    checkpoint = args.output/"train.pt"
    command = ["train.py", *map(str, dirs), "--prior-games", str(prior),
               "--model-version", str(v), "--device", args.device, "--epochs", "1",
               "--replay-ratio", str(cfg["replay_ratio"]), "--seed", str(20261219+v-1),
               "--val-fraction", str(cfg["validation"]), "--batch-size", "256",
               "--replay-window-shards", str(cfg["window"]), "--checkpoint", str(checkpoint),
               "--export-rdnn", str(args.output/"model.rdnn"),
               "--architecture", state["performance"]["architecture"]]
    if v == 3 and cfg.get("reset_v2_optimizer"):
        command += ["--init-rdnn", str(args.data/"models/candidate_v2.rdnn")]
    else:
        command += ["--continue-checkpoint", str(parent)]

    def compare(paths, minimum, workers=0):
        report["files"] = len(paths)
        serial = clock("python_serial", scan, paths, minimum)
        parallel = clock("python_parallel", scan, paths, minimum, args.workers)
        if serial != parallel:
            raise ValueError("parallel preflight changed ordered metadata")
        report["ordered_rows_equal"] = True
        report["scan_workers"] = args.workers
        return serial

    loader = train.make_loader
    def measured_loader(*a, **kw):
        phase = "train" if a[2] else "validation"
        stream = loader(*a, **kw)
        t = time.perf_counter()
        iterator = iter(stream)
        waited = time.perf_counter()-t
        count = 0
        while True:
            start = time.perf_counter()
            batch = next(iterator, None)
            waited += time.perf_counter()-start
            if batch is None:
                break
            count += 1
            yield batch
        seconds[phase+"_including_loader"] = time.perf_counter()-t
        seconds[phase+"_loader_wait_subset"] = waited
        report[phase+"_batches"] = count

    from contextlib import ExitStack
    from functools import partial
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys,"argv",command))
        stack.enter_context(patch.object(train,"scan",compare))
        stack.enter_context(patch.object(train,"make_loader",measured_loader))
        for name in ("expand_inputs","validate_replay","split_shards","make_dataset",
                     "atomic_torch_save","export_rdnn","restore_adamw"):
            stack.enter_context(patch.object(train,name,partial(clock,name,getattr(train,name))))
        clock("trainer_with_extra_scan", train.main)
    seconds["trainer_excluding_extra_scan"] = seconds["trainer_with_extra_scan"]-seconds["python_parallel"]
    expected = torch.load(reference,map_location="cpu",weights_only=False)
    actual = torch.load(checkpoint.with_name("train.best.pt"),map_location="cpu",weights_only=False)
    for key in ("seed","architecture","model_version","training_budget","replay_manifest",
                "train_manifest","val_manifest","split_seed"):
        if actual[key] != expected[key]:
            raise ValueError(f"reference mismatch: {key}")
    report.update(manifests_equal=True,budget=actual["training_budget"],
                  loss=actual["best_metric"],original_loss=expected["best_metric"],
                  rdnn_equal=file_sha256(args.output/"model.rdnn")==file_sha256(folder/"model.rdnn"))
    result = json.dumps(report,indent=2,allow_nan=False)
    (args.output/"summary.json").write_text(result+"\n")
    print(result)


if __name__ == "__main__":
    main()
