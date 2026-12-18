from __future__ import annotations

import argparse
from pathlib import Path
import torch

from model import RussianDraughtsNet, initialize_bootstrap, from_parameters
from model_io import export_rdnn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--model-version", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20260922)
    args = ap.parse_args()

    model = RussianDraughtsNet()
    if args.checkpoint:
        obj = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
        model = from_parameters(state)
        model.load_state_dict(state)
    else:
        initialize_bootstrap(model, args.seed)
    meta = export_rdnn(model, Path(args.output), args.model_version)
    print(f"exported {meta.weight_count} f32 weights to {args.output}")
    print(f"model family/version: 0x{meta.model_family:016x}/{meta.model_version}")
    print(f"payload crc32: {meta.payload_crc32:08x}")


if __name__ == "__main__":
    main()
