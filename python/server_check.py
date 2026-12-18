"""Read-only validation of trusted homeneuron inputs."""
import argparse
import json
from pathlib import Path
import torch

from arena_control import check_space
from auto_train import verify
from model_io import MODEL_FAMILY
from replay_guard import prior_games
from replay_legal import validate_replay


def check(data, device="cuda"):
    check_space(data, 5)
    digest = verify(data/"models/candidate_v2.rdnn", data/"checkpoints/gen002.best.pt", 2)
    validate_replay(sorted((data/"replay/run_gen001").rglob("*.rdz")))
    games = prior_games(data/"replay/run_gen001", MODEL_FAMILY)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.cuda.get_device_name()
    return dict(device=device, unique_gen001=len(games), model_sha256=digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(json.dumps(check(parser.parse_args().data)))
