from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from project_version import print_banner
from torch_dataset import collate_training
from train import evaluate, policy_loss, split_shards, shard_identity

print_banner("trainer selftest")


def old_policy_loss(logits, visits, ranges):
    losses = []
    for start, end, valid in ranges:
        if not valid or end <= start:
            continue
        target = visits[start:end]
        target = target / target.sum().clamp_min(1.0)
        losses.append(-(target * F.log_softmax(logits[start:end], dim=0)).sum())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


logits_a = torch.tensor([0.2, -0.1, 0.5, 1.0, 0.0, -0.3], dtype=torch.float64, requires_grad=True)
visits = torch.tensor([1.0, 2.0, 3.0, 5.0, 1.0, 4.0], dtype=torch.float64)
owners = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long)
valid = torch.tensor([True, True, True], dtype=torch.bool)
ranges = [(0, 3, True), (3, 5, True), (5, 6, True)]
new = policy_loss(logits_a, visits, owners, valid)
new.backward()
new_grad = logits_a.grad.detach().clone()

logits_b = logits_a.detach().clone().requires_grad_(True)
old = old_policy_loss(logits_b, visits, ranges)
old.backward()
old_grad = logits_b.grad.detach().clone()

if not torch.allclose(new.detach(), old.detach(), atol=1e-12, rtol=1e-12):
    raise SystemExit(f"policy loss mismatch: new={new.item()} old={old.item()}")
if not torch.allclose(new_grad, old_grad, atol=1e-12, rtol=1e-12):
    raise SystemExit(f"policy gradient mismatch: max={torch.max(torch.abs(new_grad-old_grad)).item()}")
print("vectorized policy loss: OK")
print(f"loss={new.item():.12f}, max_grad_diff={torch.max(torch.abs(new_grad-old_grad)).item():.3e}")


class DummyModel(torch.nn.Module):
    def forward(self, states, owners, from_sq, to_sq, capmask, meta):
        marker = states[:, 0, 0, 0]
        wdl = torch.stack((marker * 0.7 + 0.2, -marker * 0.3, marker * 0.1 - 0.1), dim=1)
        if owners.numel():
            logits = marker.index_select(0, owners) * 0.25 + from_sq.float() * 0.03 - to_sq.float() * 0.02
        else:
            logits = torch.empty((0,), dtype=states.dtype, device=states.device)
        return wdl, logits


def make_item(i):
    state = torch.zeros((41, 8, 8), dtype=torch.float32)
    state[0, 0, 0] = (i - 17) / 11.0
    move_count = 1 + (i % 4)
    moves = []
    visits = []
    for m in range(move_count):
        moves.append((m, (m + i + 1) % 32, np.zeros(32, np.float32), np.zeros(8, np.float32)))
        visits.append(float((m + 1) * ((i % 3) + 1)))
    return {
        "state": state,
        "value": (-1, 0, 1)[i % 3],
        "policy_valid": True,
        "has_draw_claim": False,
        "claim_visits": 0,
        "moves": moves,
        "visits": torch.tensor(visits, dtype=torch.float32),
    }


items = [make_item(i) for i in range(46)]


def batches(size):
    return [collate_training(items[i:i + size]) for i in range(0, len(items), size)]


model = DummyModel()
metrics = [evaluate(model, batches(bs), "cpu") for bs in (1, 7, 32, 64)]
base = metrics[0]
for bs, got in zip((1, 7, 32, 64), metrics):
    for key in ("loss", "value_loss", "policy_loss", "value_acc", "policy_top1"):
        if not math.isclose(got[key], base[key], rel_tol=1e-7, abs_tol=1e-7):
            raise SystemExit(f"validation metric depends on batch size {bs}: {key}: {got[key]} != {base[key]}")
print("validation weighting is batch-size invariant: OK")

# Fake immutable replay metadata: path, samples, policies, family, version, crc, mtime.
info100 = [
    (f"game_{i:04}.rdz", 40 + i % 9, 200 + i, 0x1234, 2, 0xA0000000 + i, i, str(i))
    for i in range(100)
]
train100, val100 = split_shards(info100, 0.10, 123456)
info110 = info100 + [
    (f"game_{i:04}.rdz", 40 + i % 9, 200 + i, 0x1234, 2, 0xA0000000 + i, i, str(i))
    for i in range(100, 110)
]
train110, val110 = split_shards(info110, 0.10, 123456)
old_membership = {shard_identity(x): "train" for x in train100}
old_membership.update({shard_identity(x): "val" for x in val100})
new_membership = {shard_identity(x): "train" for x in train110}
new_membership.update({shard_identity(x): "val" for x in val110})
changed = [k for k, v in old_membership.items() if new_membership[k] != v]
if changed:
    raise SystemExit(f"stable replay split moved {len(changed)} old shard(s)")
print("stable replay split survives append: OK")

# Bounded mmap/FD cache regression using tiny valid immutable shards.
import struct
import tempfile
import zlib
from pathlib import Path
from torch_dataset import MixedReplayDataset
from train import validate_best_checkpoint


def write_tiny_shard(path: Path, ordinal: int):
    family = 0x52445A4E4E303031
    white, black = 0x00000FFF, 0xFFF00000
    position_key = white | (black << 32)
    move = 0x0000010C00000000  # initial 8->12 quiet move
    sample = bytearray(168)
    sample[0:16] = position_key.to_bytes(16, "little")
    p = 128
    struct.pack_into("<BB", sample, p, 1, 1); p += 2
    struct.pack_into("<H", sample, p, 0); p += 2
    struct.pack_into("<6B", sample, p, 0, 0, 0, 0, 0, 0); p += 6
    p += 2
    struct.pack_into("<Q", sample, p, move); p += 8
    struct.pack_into("<I", sample, p, 0); p += 4
    struct.pack_into("<HH", sample, p, 1, 1); p += 4
    struct.pack_into("<I", sample, p, 0); p += 4
    struct.pack_into("<f", sample, p, ordinal / 100.0); p += 4
    struct.pack_into("<b", sample, p, (-1, 0, 1)[ordinal % 3])
    policy = struct.pack("<QII", move, 31 + ordinal, 0)
    payload = bytes(sample) + policy
    crc = zlib.crc32(payload) & 0xFFFF_FFFF
    header = bytearray(64)
    header[:8] = b"RDZDATA\0"
    struct.pack_into("<5H", header, 8, 1, 64, 168, 16, 8)
    struct.pack_into("<5I", header, 20, 1, 1, crc, 1, 1)
    struct.pack_into("<2Q", header, 40, family, 3)
    path.write_bytes(bytes(header) + payload)


with tempfile.TemporaryDirectory(prefix="rdz-lru-") as td:
    paths = []
    for i in range(7):
        p = Path(td) / f"game_{i:03}.rdz"
        write_tiny_shard(p, i)
        paths.append(p)
    from train import shard_info, make_dataset
    checked = shard_info(paths, 0, 0)
    assert len({x[7] for x in checked}) == 1
    compact = make_dataset(checked, 2)
    assert len(compact) == len(paths) and not compact.indices
    assert compact[-1]["value"] == compact[len(paths)-1]["value"]
    compact.close()
    ds = MixedReplayDataset(paths, max_open_shards=2, prevalidated=False)
    for i in range(len(ds)):
        _ = ds[i]
        if ds.open_shards > 2:
            raise SystemExit(f"replay mmap cache exceeded limit: {ds.open_shards}")
    ds.close()
print("bounded replay mmap/FD cache: OK")

if not validate_best_checkpoint(
    {"checkpoint_kind": "best", "run_id": "run-a", "model_version": 4, "epoch": 7},
    "run-a", 4, 7,
):
    raise SystemExit("valid best checkpoint lineage rejected")
if validate_best_checkpoint(
    {"checkpoint_kind": "best", "run_id": "FOREIGN", "model_version": 4, "epoch": 7},
    "run-a", 4, 7,
):
    raise SystemExit("foreign best checkpoint lineage accepted")
print("checkpoint lineage guard: OK")

# CI builds the real Rust worker before running this test.
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

engine = Path(__file__).resolve().parents[1] / "target/release/examples/nn_selfplay_shared"
if engine.is_file():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        cmd = [sys.executable, str(Path(__file__).with_name("auto_train.py")), temp,
               "--bootstrap", "--engine", str(engine), "--device", "cpu",
               "--workers", "2", "--sims", "8", "--games", "6", "--chunk", "6",
               "--window", "10", "--validation", "0", "--minimum", "0.1", "--until", "3"]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run(cmd, check=True, env=env, timeout=300)
        state = root / "auto-test35/state.json"
        saved = state.read_bytes()
        assert json.loads(saved)["latest"] == 3
        assert json.loads(saved)["config"]["temperature_plies"] == 20
        assert "temperature_plies=20" in next((root / "auto-test35").rglob("worker.meta")).read_text()
        trained = torch.load(root/"auto-test35/v000003/train.best.pt", map_location="cpu", weights_only=False)
        assert trained["replay_loader"]["codec"] == "vector" and trained["replay_loader"]["workers"] == 0
        del trained
        budget = json.loads(saved)["budget"]
        assert budget["source"] == 2 and budget["fresh"] == budget["samples"] < budget["window"]
        assert budget["steps"] == math.ceil(budget["samples"]/256)
        subprocess.run(cmd, check=True, env=env, timeout=60)
        assert state.read_bytes() == saved
        shard_path = next((root / "auto-test35").rglob("*.rdz"))
        original = shard_path.read_bytes()
        shard_path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        failed = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60)
        assert failed.returncode and "replay changed" in failed.stderr
        assert state.read_bytes() == saved
        shard_path.write_bytes(original)
        assert len(list((root / "auto-test35").glob("v*/part*/summary.json"))) == 2
        print("automatic training v1 -> v2 -> v3 and restart OK")

        # Use distinct real trained weights for both colours in a paired arena.
        repo = engine.parents[3]
        subprocess.run(["cargo", "build", "--release", "--example", "nn_match"],
                       cwd=repo, check=True)
        arena = engine.with_name("nn_match")
        a = root / "auto-test35/v000003/model.rdnn"
        b = root / "auto-test35/v000002/model.rdnn"
        def match(first, second, torch_backend):
            arena_env = env.copy()
            arena_env.pop("AZ_TORCH_DEVICE", None)
            if torch_backend:
                arena_env.update(AZ_TORCH_DEVICE="cpu", AZ_TORCH_BATCH="16")
            log = subprocess.check_output([arena, first, second, "8", "2", "4", "20261220", "2"],
                                          env=arena_env, cwd=repo, text=True, timeout=180)
            result = json.loads(log.splitlines()[-1])
            print("arena smoke", result)
            assert result["a_crc"] != result["b_crc"]
            assert result["pairs"] == sum(result["pentanomial"]) == 2
            assert result["wins"] + result["losses"] + result["draws"] == 4
            assert result["aborted"] == 0
            assert (result["backend"] == "torch-cpu") == torch_backend
            return result
        match(a, b, False)
        forward = match(a, b, True)
        reverse = match(b, a, True)
        assert forward["a_crc"] == reverse["b_crc"]
        assert forward["pentanomial"] == reverse["pentanomial"][::-1]

        # Simulate a reboot after training, before the v3 arena was committed.
        interrupted = json.loads(saved)
        interrupted["pending_pairs"] = 2
        state.write_text(json.dumps(interrupted))
        cmd[-1] = "4"
        subprocess.run(cmd + ["--arena", str(arena), "--every", "1", "--pairs", "2"], check=True, env=env, timeout=240)
        resumed = json.loads(state.read_text())
        assert resumed["latest"] == 4 and resumed["champion"] == 2
        assert "pending_pairs" not in resumed
        assert (root / "auto-test35/v000003/arena.json").is_file()
        history = json.loads((root / "auto-test35/progress.json").read_text())["history"]
        assert [r["version"] for r in history] == [2, 3, 4]
        assert history[-1]["parent"]["opponent"] == 3 and history[-1]["arena"]["opponent"] == 2
        assert history[-1]["checks_without_promotion"] == 2 and history[-1]["games_hour"] > 0
        assert history[-1]["samples_sec"] > 0 and history[-1]["loss_kind"] == "train"
        print("pending arena recovered, champion retained, learner advanced to v4")

        # Exercise the actual production entry point with a real generated v2.
        import shutil
        (root/"models").mkdir()
        (root/"checkpoints").mkdir()
        shutil.copyfile(b, root/"models/candidate_v2.rdnn")
        shutil.copyfile(b.with_name("train.best.pt"), root/"checkpoints/gen002.best.pt")
        shutil.copytree(b.parent/"part00000000", root/"replay/run_gen001")
        from server_check import check
        assert check(root, "cpu")["unique_gen001"] > 0
        cmd.remove("--bootstrap")
        cmd[3:3] = ["--grow-at", "3=10x128", "--grow-at", "5=15x128"]
        cmd[-1] = "3"
        subprocess.run(cmd, check=True, env=dict(env, AZ_REPLAY_SCAN_WORKERS="2"), timeout=180)
        production = json.loads((root/"auto35/state.json").read_text())
        assert production["latest"] == 3 and production["champion"] == 2
        assert production["performance"]["architecture"] == "10x128"
        assert production["champion_sha256"] == interrupted["champion_sha256"]
        wide = root / "auto35/v000003/model.rdnn"
        subprocess.run([sys.executable, str(repo/"python/profile_generation.py"), str(root),
                        str(root/"profile"), "--version", "3", "--workers", "2", "--device", "cpu"],
                       env=env, check=True, timeout=180)
        profile = json.loads((root/"profile/summary.json").read_text())
        assert profile["rdnn_equal"], "CPU serial and parallel updates diverged"
        assert profile["ordered_rows_equal"] and profile["manifests_equal"]
        assert profile["budget"] == production["budget"] and profile["train_batches"] > 0
        match(wide, b, True)
        short = subprocess.run([engine, wide, root/"wide", "2", "4", "2", "123", "wide", "1", "1", "0"],
                       cwd=repo, env=dict(env, AZ_TORCH_DEVICE="cpu"), capture_output=True, text=True, timeout=120)
        assert short.returncode == 1, (short.stdout, short.stderr)
        summary = json.loads(short.stdout.splitlines()[-1])
        assert summary["errors"] == 0 and summary["truncated"] == 2
        print("production v2 import and v3 handoff OK")
        output = subprocess.check_output([
            sys.executable, str(repo/"python/architecture_bench.py"), str(root/"replay/run_gen001"),
            "--device", "cpu", "--batch", "2", "--warmup", "1", "--steps", "1"
        ], env=env, text=True, timeout=180)
        rows = [json.loads(line) for line in output.splitlines()]
        assert len({r["batch_sha256"] for r in rows}) == 1
        assert [(r["blocks"], r["channels"]) for r in rows] == [(6,64), (10,128), (15,128)]
        assert all(r["training"]["positions_sec"] > 0 and r["inference"]["positions_sec"] > 0 for r in rows)
        print("architecture sizes", [r["parameters"] for r in rows])

        # Real immutable replay: identical sampled batch order and train-step
        # inputs across scalar, vector, and worker-prefetch modes.
        from types import SimpleNamespace
        from bench_training import run, assert_batch_parity
        from train import expand_inputs, shard_info
        replay_info = shard_info(expand_inputs([str(root/"replay/run_gen001")]), 0, 0)
        bench_args = SimpleNamespace(device="cpu", batch_size=2, model=b, steps=1, warmup=1)
        bench_indices = [0, 1, 2, 3]
        assert_batch_parity(replay_info, bench_indices, 2)
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            bench_rows = [run(bench_args, replay_info, bench_indices, codec, workers, 42)
                          for codec, workers in (("scalar",0),("vector",0),("scalar",1),("vector",1))]
        finally:
            torch.set_num_threads(old_threads)
        assert len({r["indices_sha256"] for r in bench_rows}) == 1
        assert all(r["samples"] == 2 and r["samples_sec"] > 0 for r in bench_rows)
        for key in ("value_loss", "policy_loss"):
            assert all(math.isclose(r[key], bench_rows[0][key], abs_tol=1e-7, rel_tol=1e-7)
                       for r in bench_rows), bench_rows
        print("real replay training benchmark parity OK")

        from train import make_dataset, make_loader
        from itertools import islice
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        scalar_ds = make_dataset(replay_info, 32, batch_state=False)
        vector_ds = make_dataset(replay_info, 32)
        try:
            scalar_batches = list(islice(make_loader(scalar_ds, 4, True, 123, 0), 2))
            vector_batches = list(islice(make_loader(vector_ds, 4, True, 123, 1), 2))
            for baseline, candidate in zip(scalar_batches, vector_batches):
                for key in baseline:
                    if isinstance(baseline[key], torch.Tensor):
                        assert torch.equal(baseline[key], candidate[key]), key
                    else:
                        assert baseline[key] == candidate[key], key
        finally:
            scalar_ds.close()
            vector_ds.close()
            torch.set_num_threads(old_threads)
        assert len(scalar_batches) == len(vector_batches) == 2
        print("production replay loader order and tensor parity OK")

        # Resident precision/layout benchmark: CPU control and channels-last.
        # CUDA AMP is measured on the server, not emulated by CPU CI.
        from bench_precision import make_batches, run_seed
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            precision_args = SimpleNamespace(device="cpu", model=b, warmup=1,
                                             inference_steps=2, training_steps=2)
            precision_batches = make_batches(replay_info, bench_indices, 2, torch.device("cpu"))
            precision_rows = run_seed(precision_args, precision_batches,
                                      ["fp32-nchw","fp32-nhwc"], 42)
            for row in precision_rows:
                assert "error" not in row and "training_error" not in row, row
                assert row["parity"]["inference_guard"] and row["parity"]["training_guard"], row
                assert row["inference"]["samples"] == row["training"]["samples"] == 4
        finally:
            torch.set_num_threads(old_threads)
        print("resident precision/layout benchmark CPU parity OK")

        # Fresh-architecture screen on distinct real replay shards: same
        # updates, one validation shard, research-only final weights.
        from bench_architectures import run_architecture
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            assert len(replay_info) >= 2
            arch_args = SimpleNamespace(device="cpu", batch_size=4, workers=0,
                                        lr=1e-3, inference_steps=2, inference_warmup=1,
                                        weights_dir=root/"research-only")
            arch_draws = [[0, 1, 2, 3]]
            arch_probe = make_batches(replay_info[:1],arch_draws[0],4,torch.device("cpu"))
            arch_rows = [run_architecture(arch_args,name,42,replay_info[:1],replay_info[1:2],
                                         arch_draws,arch_probe,"test-replay")
                         for name in ("6x64","6x64-se")]
            assert len({r["epochs"][0]["indices_sha256"] for r in arch_rows}) == 1
            assert math.isclose(arch_rows[0]["initial_validation"]["loss"],
                                arch_rows[1]["initial_validation"]["loss"], rel_tol=1e-7, abs_tol=1e-7)
            for row in arch_rows:
                assert row["training_samples"] == 4 and row["training_steps"] == 1
                assert row["resident_inference"]["samples"] == 8
                artifact = torch.load(arch_args.weights_dir/row["research_weights"],
                                      map_location="cpu",weights_only=True)
                assert artifact["format"] == "architecture-research-v1"
        finally:
            torch.set_num_threads(old_threads)
        print("real replay architecture research screen OK")

from test_arena_control import test_control
test_control()

from test_budget import test_budget
test_budget()
from train import make_loader
for count in (3, 7, 19):
    def indices():
        loader = make_loader(list(range(7)), 4, True, 42, samples=count)
        return list(loader.sampler)
    draws = indices()
    assert draws == indices() and len(draws) == count
    assert len(set(draws[:7])) == min(7,count)
print("budget sampler reproducibility OK")

if engine.is_file():
    from test_benchmark import test_benchmark
    subprocess.run(["cargo", "build", "--example", "nn_bench"], cwd=engine.parents[3], check=True)
    test_benchmark(engine.parents[3])

from test_progress import test_progress
test_progress()

from test_architecture import test_architecture, test_growth
test_architecture()
test_growth()
