"""Sequential Linux self-play/training loop. Use only trusted local checkpoints."""
import argparse
import time
import progress
import math
import zlib
from model_io import HEADER_SIZE, MODEL_FAMILY
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil
from replay_guard import fingerprint, prior_games
from process_guard import execute as execute_stage
from checkpoint_guard import file_sha256, restore_adamw
from durable_io import atomic_write, sync_directory

from arena_control import assess, check_space, prune
import torch
from model import RussianDraughtsNet
from model_io import load_rdnn, network_for_file

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, obj):
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8"))


def verify(model, checkpoint, version):
    net = network_for_file(model)
    meta = load_rdnn(net, model)
    if meta.model_family != MODEL_FAMILY or meta.model_version != version:
        raise ValueError("wrong RDNN version")
    if checkpoint:
        obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (obj["model_version"] != version or obj["model_family"] != meta.model_family
                or not obj["optimizer"]["state"] or obj["checkpoint_kind"] != "best"
                or obj["epoch"] != obj["best_epoch"]):
            raise ValueError("wrong checkpoint or optimizer")
        other = RussianDraughtsNet(blocks=len(net.blocks), channels=net.channels)
        other.load_state_dict(obj["model"])
        restore_adamw(torch.optim.AdamW(other.parameters()), obj["optimizer"])
        if any(not torch.equal(a, b) for a, b in zip(net.parameters(), other.parameters())):
            raise ValueError("RDNN and checkpoint weights differ")
    return file_sha256(model)


def execute(cmd, log, env, timeout):
    return execute_stage(cmd, log, env, ROOT, timeout)


def tournament(args, home, state, env):
    v, champion = state["latest"], state["champion"]
    folder = home / f"v{v:06}"
    candidate = folder / "model.rdnn"
    opponent = (args.data / "models/candidate_v2.rdnn" if champion == 2 and not args.bootstrap
                else home / f"v{champion:06}/model.rdnn")
    if file_sha256(folder / "train.best.pt") != state["checkpoint_sha256"]:
        raise ValueError("candidate checkpoint changed")
    if verify(candidate, folder / "train.best.pt", v) != state["sha256"]:
        raise ValueError("candidate changed")
    digest = verify(opponent, None, champion)
    if digest != state["champion_sha256"]:
        raise ValueError("champion changed")
    seed = 20261220 + v
    pairs = state["pending_pairs"]
    def play_match(path_b, version, name):
        cmd = [args.arena, candidate, path_b, args.sims, pairs, 4, seed, args.workers]
        result = json.loads(execute(cmd, folder / (name+".log"), env, args.stage_timeout_seconds))
        for key, path in (("a_crc", candidate), ("b_crc", path_b)):
            if result[key] != f"{zlib.crc32(path.read_bytes()[HEADER_SIZE:]):08x}":
                raise ValueError("arena model mismatch")
        analysis = assess(result, pairs)
        report = dict(candidate=v, opponent=version, seed=seed, simulations=args.sims,
                      result=result, **analysis)
        write_json(folder / (name+".json"), report)
        return report

    if champion != v-1:
        parent = home / f"v{v-1:06}/model.rdnn"
        if verify(parent, None, v-1) != state["parent_sha256"]:
            raise ValueError("parent changed")
        play_match(parent, v-1, "parent")
    analysis = play_match(opponent, champion, "arena")
    result = analysis["result"]
    state["evaluated"] = True
    if analysis["promote"]:
        state.update(champion=v, champion_sha256=state["sha256"])
    del state["pending_pairs"]
    write_json(folder / "generation.json", state)
    write_json(home / "state.json", state)
    elo = analysis["elo"]
    label = f"{elo:+.1f}" if elo is not None else "нет конечной оценки"
    print(f"Арена v{v} против v{champion}. Счёт {result['score']:.1%}, "
          f"интервал 95% [{analysis['low']:.1%}, {analysis['high']:.1%}], "
          f"ΔElo {label}. Чемпион v{state['champion']}", flush=True)


def cycle(args, home, env):
    data = args.data
    config = {k: v for k, v in vars(args).items() if k not in ("until", "data", "arena", "every", "pairs", "reserve", "prune", "stage_timeout_seconds")}
    if not args.reset_v2_optimizer:
        config.pop("reset_v2_optimizer", None)
    state_file = home / "state.json"
    excluded = home / "prior-games.json"
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state.get("schema") != 35:
            raise ValueError("unsupported run state; use a fresh data directory")
        if state["config"] != config:
            raise ValueError("settings changed; restore original options")
        if hashlib.sha256(excluded.read_bytes()).hexdigest() != state["prior_sha256"]:
            raise ValueError("prior game exclusion list changed")
        for path in state["replay"]:
            if fingerprint(data/path) != state["replay_sha256"][path]:
                raise ValueError(f"replay changed since last commit: {path}")
    else:
        start = 1 if args.bootstrap else 2
        model = ROOT / "models/bootstrap_a2_v1.rdnn" if args.bootstrap else data / "models/candidate_v2.rdnn"
        checkpoint = None if args.bootstrap else data / "checkpoints/gen002.best.pt"
        digest = verify(model, checkpoint, start)
        initial = [] if args.bootstrap else ["replay/run_gen001"]
        if initial and not any((data / initial[0]).rglob("*.rdz")):
            raise ValueError("missing gen001 replay")
        state = dict(schema=35, config=config, latest=start, champion=None if args.bootstrap else 2,
                     sha256=digest, checkpoint_sha256=file_sha256(checkpoint) if checkpoint else None, replay=initial)
        state["champion_sha256"] = digest if not args.bootstrap else None
        write_json(excluded, prior_games(data/initial[0], MODEL_FAMILY) if initial else [])
        state["prior_sha256"] = hashlib.sha256(excluded.read_bytes()).hexdigest()
        state["replay_sha256"] = {p: fingerprint(data/p) for p in initial}
        write_json(state_file, state)

    def refresh():
        report = progress.build(home)
        write_json(home / "progress.json", report)
        if report["history"]:
            progress.display(report["history"][-1])

    current = state["latest"]
    existing = (None if current == 1 else data/"checkpoints/gen002.best.pt"
                if current == 2 and not args.bootstrap else home/f"v{current:06}/train.best.pt")
    if (file_sha256(existing) if existing else None) != state["checkpoint_sha256"]:
        raise ValueError("parent checkpoint changed")
    refresh()
    while state.get("pending_pairs") or state["latest"] < args.until:
        if state.get("pending_pairs"):
            check_space(home, args.reserve)
            tournament(args, home, state, env)
            refresh()
            continue
        if args.prune:
            prune(home, state["replay"], state["latest"])
        check_space(home, args.reserve)
        v = state["latest"]
        if v == 1:
            model, checkpoint = ROOT / "models/bootstrap_a2_v1.rdnn", None
        elif v == 2 and not args.bootstrap:
            model, checkpoint = data / "models/candidate_v2.rdnn", data / "checkpoints/gen002.best.pt"
        else:
            model = home / f"v{v:06}/model.rdnn"
            checkpoint = model.with_name("train.best.pt")
        if (file_sha256(checkpoint) if checkpoint else None) != state["checkpoint_sha256"]:
            raise ValueError("parent checkpoint changed")
        if verify(model, checkpoint, v) != state["sha256"]:
            raise ValueError("parent model changed")
        folder = home / f"v{v+1:06}"
        folder.mkdir(exist_ok=True)
        log = folder / "cycle.log"
        replay = list(state["replay"])
        hashes = dict(state["replay_sha256"])
        seconds = published = 0
        for offset in range(0, args.games, args.chunk):
            count = min(args.chunk, args.games-offset)
            part = folder / f"part{offset:08}"
            if not part.exists():
                check_space(home, args.reserve)
                tmp = Path(tempfile.mkdtemp(dir=folder, prefix=".pending-"))
                try:
                    seed = int.from_bytes(hashlib.sha256(f"az23/{v}/{offset}".encode()).digest()[:8], "little")
                    print(f"Самоигра v{v}, партии {offset+1}–{offset+count}", flush=True)
                    started = time.monotonic()
                    summary = json.loads(execute([args.engine, model, tmp, count, args.sims, 256,
                        seed, f"g{v:06}_{offset:08}", args.workers, 1, 1000], log, env, args.stage_timeout_seconds))
                    if (summary["games"] != count or summary["errors"] or
                            summary["published"] < count * args.minimum or
                            summary["published"] != len(list(tmp.rglob("*.rdz")))):
                        raise RuntimeError(f"bad self-play batch: {summary}")
                    summary.update(seconds=time.monotonic()-started, sha256=fingerprint(tmp), parent_sha256=state["sha256"], offset=offset)
                    write_json(tmp / "summary.json", summary)
                    tmp.rename(part)
                    sync_directory(folder)
                finally:
                    if tmp.exists():
                        shutil.rmtree(tmp)
            elif fingerprint(part) != json.loads((part/"summary.json").read_text())["sha256"]:
                raise ValueError(f"replay chunk changed: {part}")
            summary = json.loads((part / "summary.json").read_text())
            if (summary.get("parent_sha256") != state["sha256"] or summary.get("offset") != offset
                    or summary["games"] != count or summary["errors"] or summary["published"] < count*args.minimum):
                raise ValueError("replay chunk does not match generation")
            if len(list(part.rglob("*.rdz"))) != summary["published"]:
                raise ValueError("missing replay files")
            seconds += summary["seconds"]
            published += summary["published"]
            replay.append(str(part.relative_to(data)))
            hashes[replay[-1]] = summary["sha256"]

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
               "--prior-games", excluded, "--model-version", v+1, "--device", args.device, "--epochs", args.epochs,
               "--replay-ratio", args.replay_ratio, "--batch-size", 256, "--seed", 20261219+v, "--val-fraction", args.validation,
               "--replay-window-shards", args.window, "--checkpoint", folder / "train.pt",
               "--export-rdnn", out]
        target = args.architecture
        for generation, scheduled_arch in args.grow_at:
            if generation <= v+1:
                target = scheduled_arch
        cmd += ["--architecture", target]
        if checkpoint and not (v == 2 and args.reset_v2_optimizer):
            cmd += ["--continue-checkpoint", checkpoint]
        else:
            cmd += ["--init-rdnn", model]
        check_space(home, args.reserve)
        started = time.monotonic()
        execute(cmd, log, env, args.stage_timeout_seconds)
        training = time.monotonic()-started
        digest = verify(out, best, v+1)
        info = torch.load(best, map_location="cpu", weights_only=False)
        budget = info["training_budget"]
        if not budget or budget["source"] != v or budget["ratio"] != args.replay_ratio:
            raise ValueError("unexpected training budget")
        state.update(parent_sha256=state["sha256"], evaluated=False, performance=dict(
            device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
            architecture=info["architecture"], published=published, attempts=args.games, selfplay_seconds=seconds,
            games_hour=published*3600/seconds, training_seconds=training,
            samples_sec=budget["samples"]/training, loss=info["best_metric"],
            loss_kind="val" if info["val_manifest"] else "train"))
        del info
        state["replay_sha256"] = {p: hashes[p] for p in replay}
        state.update(latest=v+1, sha256=digest, checkpoint_sha256=file_sha256(best), replay=replay, budget=budget)
        if state["champion"] is None:
            state.update(champion=v+1, champion_sha256=digest)
        elif args.every and (v+1-2) % args.every == 0:
            state["pending_pairs"] = args.pairs
        print(f"Поколение {v+1}, окно до {min(size,args.window)} партий, чемпион v{state['champion']}")
        write_json(folder / "generation.json", state)
        write_json(state_file, state)
        refresh()
        print(f"Готова v{v+1}, SHA256 {digest}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--reset-v2-optimizer", action="store_true", help="start matched architecture lines with fresh AdamW at v3 only")
    p.add_argument("--architecture", choices=["auto", "6x64", "10x128", "15x128"], default="auto")
    p.add_argument("--grow-at", action="append", default=[], metavar="VERSION=SIZE")
    p.add_argument("--until", type=int, required=True, help="absolute target version")
    p.add_argument("--bootstrap", action="store_true", help="isolated test starting at v1")
    p.add_argument("--engine", default="nn_selfplay_shared")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    for name, default in dict(games=1000, chunk=250, sims=800, workers=32, epochs=1, window=10000).items():
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--temperature-plies", type=int, default=20)
    p.add_argument("--replay-ratio", type=float, default=1.0)
    p.add_argument("--validation", type=float, default=0.1)
    p.add_argument("--minimum", type=float, default=0.9)
    p.add_argument("--arena", default="nn_match")
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--reserve", type=int, default=5)
    p.add_argument("--stage-timeout-seconds", type=int, default=14400)
    p.add_argument("--prune", action="store_true")
    args = p.parse_args()
    schedule = []
    previous = 1 if args.bootstrap else 2
    sizes = ["auto", "6x64", "10x128", "15x128"]
    current = args.architecture
    for item in args.grow_at:
        version, _, size = item.partition("=")
        if (not version.isdecimal() or int(version) <= previous or size not in sizes[2:]
                or sizes.index(size) <= sizes.index(current)):
            p.error("expected increasing --grow-at VERSION=10x128 or VERSION=15x128")
        previous, current = int(version), size
        schedule.append([previous, current])
    args.grow_at = schedule
    if not math.isfinite(args.replay_ratio) or args.replay_ratio <= 0:
        p.error("invalid replay ratio")
    if not 0 <= args.temperature_plies <= 256:
        p.error("temperature plies must be in 0..256")
    if args.window < args.games:
        p.error("window must fit a complete fresh generation")
    if args.epochs != 1:
        p.error("auto training uses exactly one epoch per update")
    if not 0 < args.stage_timeout_seconds <= 7 * 86400:
        p.error("stage timeout must be 1..604800 seconds")
    if args.every < 0 or args.pairs < 1 or args.reserve < 0:
        p.error("invalid arena or disk settings")
    if (min(args.games, args.chunk, args.workers, args.epochs, args.window, args.until) < 1
            or args.sims < 2 or args.workers > 32 or not 0 < args.minimum <= 1
            or not 0 <= args.validation < 1):
        p.error("invalid loop configuration")
    args.data = args.data.resolve()
    home = args.data / ("auto-test35" if args.bootstrap else "auto35")
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, AZ_TORCH_DEVICE=args.device, AZ_TORCH_BATCH="256")
    env["AZ_TEMPERATURE_PLIES"] = str(args.temperature_plies)
    env.pop("AZ_GAME_IDS", None)
    with (home / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cycle(args, home, env)


if __name__ == "__main__":
    main()
