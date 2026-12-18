"""Sequential Linux self-play/training loop. Use only trusted local checkpoints."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from model import RussianDraughtsNet
from model_io import load_rdnn

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def verify(model, checkpoint, version):
    net = RussianDraughtsNet()
    meta = load_rdnn(net, model)
    if meta.model_version != version:
        raise ValueError("wrong RDNN version")
    if checkpoint:
        obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (obj["model_version"] != version or obj["model_family"] != meta.model_family
                or not obj["optimizer"]["state"] or obj["checkpoint_kind"] != "best"
                or obj["epoch"] != obj["best_epoch"]):
            raise ValueError("wrong checkpoint or optimizer")
        other = RussianDraughtsNet()
        other.load_state_dict(obj["model"])
        if any(not torch.equal(a, b) for a, b in zip(net.parameters(), other.parameters())):
            raise ValueError("RDNN and checkpoint weights differ")
    return hashlib.sha256(model.read_bytes()).hexdigest()


def execute(cmd, log, env):
    with log.open("a") as f:
        with subprocess.Popen(list(map(str, cmd)), cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as proc:
            last = ""
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
                last = line
            if proc.wait():
                raise RuntimeError(f"command failed, see {log}")
    return last


def cycle(args, home, env):
    data = args.data
    config = {k: v for k, v in vars(args).items() if k not in ("until", "data")}
    state_file = home / "state.json"
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state["config"] != config:
            raise ValueError("settings changed; restore original options")
    else:
        start = 1 if args.bootstrap else 2
        model = ROOT / "models/bootstrap_a2_v1.rdnn" if args.bootstrap else data / "models/candidate_v2.rdnn"
        checkpoint = None if args.bootstrap else data / "checkpoints/gen002.best.pt"
        digest = verify(model, checkpoint, start)
        initial = [] if args.bootstrap else ["replay/run_gen001"]
        if initial and not any((data / initial[0]).rglob("*.rdz")):
            raise ValueError("missing gen001 replay")
        state = dict(config=config, latest=start, champion=None if args.bootstrap else 2,
                     sha256=digest, replay=initial)
        write_json(state_file, state)

    while state["latest"] < args.until:
        v = state["latest"]
        if v == 1:
            model, checkpoint = ROOT / "models/bootstrap_a2_v1.rdnn", None
        elif v == 2 and not args.bootstrap:
            model, checkpoint = data / "models/candidate_v2.rdnn", data / "checkpoints/gen002.best.pt"
        else:
            model = home / f"v{v:06}/model.rdnn"
            checkpoint = model.with_name("train.best.pt")
        if verify(model, checkpoint, v) != state["sha256"]:
            raise ValueError("parent model changed")
        folder = home / f"v{v+1:06}"
        folder.mkdir(exist_ok=True)
        log = folder / "cycle.log"
        replay = list(state["replay"])
        for offset in range(0, args.games, args.chunk):
            count = min(args.chunk, args.games-offset)
            part = folder / f"part{offset:08}"
            if not part.exists():
                tmp = Path(tempfile.mkdtemp(dir=folder, prefix=".pending-"))
                seed = int.from_bytes(hashlib.sha256(f"az23/{v}/{offset}".encode()).digest()[:8], "little")
                print(f"Самоигра v{v}, партии {offset+1}–{offset+count}", flush=True)
                summary = json.loads(execute([args.engine, model, tmp, count, args.sims, 256,
                    seed, f"g{v:06}_{offset:08}", args.workers, 1, 1000], log, env))
                if (summary["games"] != count or summary["errors"] or
                        summary["published"] < count * args.minimum or
                        summary["published"] != len(list(tmp.rglob("*.rdz")))):
                    raise RuntimeError(f"bad self-play batch: {summary}")
                write_json(tmp / "summary.json", summary)
                tmp.rename(part)
            summary = json.loads((part / "summary.json").read_text())
            if len(list(part.rglob("*.rdz"))) != summary["published"]:
                raise ValueError("missing replay files")
            replay.append(str(part.relative_to(data)))

        # Keep complete chunks at the boundary. train.py deduplicates and caps shards.
        size = 0
        for i in range(len(replay)-1, -1, -1):
            n = sum(1 for _ in (data / replay[i]).rglob("*.rdz"))
            if not n:
                raise ValueError("empty replay directory")
            size += n
            if size >= args.window:
                replay = replay[i:]
                break
        out = folder / "model.rdnn"
        best = folder / "train.best.pt"
        # Restart interrupted training from the immutable parent, never double-step AdamW.
        cmd = [sys.executable, "-u", ROOT / "python/train.py", *(data / p for p in replay),
               "--model-version", v+1, "--device", args.device, "--epochs", args.epochs,
               "--batch-size", 256, "--seed", 20261219+v, "--val-fraction", args.validation,
               "--replay-window-shards", args.window, "--checkpoint", folder / "train.pt",
               "--export-rdnn", out]
        cmd += ["--continue-checkpoint", checkpoint] if checkpoint else ["--init-rdnn", model]
        execute(cmd, log, env)
        digest = verify(out, best, v+1)
        state.update(latest=v+1, sha256=digest, replay=replay)
        write_json(folder / "generation.json", state)
        write_json(state_file, state)
        print(f"Готова v{v+1}, SHA256 {digest}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--until", type=int, required=True, help="absolute target version")
    p.add_argument("--bootstrap", action="store_true", help="isolated test starting at v1")
    p.add_argument("--engine", default="nn_selfplay_shared")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    for name, default in dict(games=1000, chunk=250, sims=800, workers=32, epochs=1, window=10000).items():
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--validation", type=float, default=0.1)
    p.add_argument("--minimum", type=float, default=0.9)
    args = p.parse_args()
    if (min(args.games, args.chunk, args.workers, args.epochs, args.window, args.until) < 1
            or args.sims < 2 or args.workers > 32 or not 0 < args.minimum <= 1
            or not 0 <= args.validation < 1):
        p.error("invalid loop configuration")
    args.data = args.data.resolve()
    home = args.data / ("auto-test" if args.bootstrap else "auto")
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, AZ_TORCH_DEVICE=args.device, AZ_TORCH_BATCH="256")
    env.pop("AZ_GAME_IDS", None)
    with (home / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cycle(args, home, env)


if __name__ == "__main__":
    main()
