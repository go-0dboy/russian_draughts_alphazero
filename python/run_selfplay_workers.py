from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from project_version import print_banner


def main() -> None:
    print_banner("parallel self-play launcher")
    ap = argparse.ArgumentParser(
        description="Run independent CPU self-play workers in parallel. Each worker keeps its own MCTS/NN state and immutable replay namespace."
    )
    ap.add_argument("model")
    ap.add_argument("replay_root")
    ap.add_argument("games", type=int, help="total attempted games across all workers")
    ap.add_argument("simulations", type=int)
    ap.add_argument("max_plies", type=int)
    ap.add_argument("base_seed", type=int)
    ap.add_argument("run_id")
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    ap.add_argument("--binary", help="path to nn_selfplay_series; defaults to ../target/release/examples/nn_selfplay_series")
    args = ap.parse_args()

    if args.games <= 0 or args.workers <= 0:
        raise SystemExit("games and workers must be positive")
    here = Path(__file__).resolve().parent
    project = here.parent
    binary = Path(args.binary).resolve() if args.binary else project / "target/release/examples/nn_selfplay_series"
    if not binary.exists():
        raise SystemExit(
            f"{binary} not found. Build once first:\n"
            "  cargo build --release --example nn_selfplay_series"
        )

    model = Path(args.model)
    if not model.is_absolute():
        model = (Path.cwd() / model).resolve()
    replay = Path(args.replay_root)
    if not replay.is_absolute():
        replay = (Path.cwd() / replay).resolve()

    counts = [args.games // args.workers] * args.workers
    for i in range(args.games % args.workers):
        counts[i] += 1

    procs: list[tuple[int, subprocess.Popen]] = []
    for worker_id, count in enumerate(counts):
        if count == 0:
            continue
        cmd = [
            str(binary), str(model), str(replay), str(count), str(args.simulations),
            str(args.max_plies), str(args.base_seed), args.run_id, str(worker_id),
        ]
        print(f"worker {worker_id}: {count} games")
        procs.append((worker_id, subprocess.Popen(cmd, cwd=project)))

    failed = []
    for worker_id, proc in procs:
        code = proc.wait()
        if code != 0:
            failed.append((worker_id, code))
    if failed:
        raise SystemExit(f"self-play workers failed: {failed}")
    print(f"parallel self-play complete: {args.games} attempted games across {len(procs)} workers")


if __name__ == "__main__":
    main()
