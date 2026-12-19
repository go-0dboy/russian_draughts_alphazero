"""Convert exact final-budget 4x64/6x64 research weights to isolated arena RDNNs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from model import RussianDraughtsNet
from model_io import export_rdnn, load_rdnn, network_for_file

# Distinct family prevents research models being accepted as production parents.
RESEARCH_FAMILY = 0x52445A4558503031
ARCHITECTURES = ("4x64", "6x64")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_screen(screen, destination):
    screen, destination = Path(screen), Path(destination)
    summary = json.loads(screen.read_text())
    config = summary["config"]
    seeds = list(range(config["seed"], config["seed"] + config["repeats"]))
    selected = {}
    for run in summary["runs"]:
        key = (run["architecture"], run["seed"])
        if key[0] in ARCHITECTURES:
            if key in selected:
                raise ValueError(f"duplicate run {key}")
            selected[key] = run
    if set(selected) != {(a,s) for a in ARCHITECTURES for s in seeds}:
        raise ValueError("incomplete matched architecture screen")
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    torch.set_num_threads(1)
    for i, seed in enumerate(seeds):
        a,b = (selected[(arch,seed)] for arch in ARCHITECTURES)
        for key in ("training_samples", "training_steps"):
            if a[key] != b[key] or a[key] <= 0:
                raise ValueError(f"unequal {key}: {seed}")
        if [e["indices_sha256"] for e in a["epochs"]] != [e["indices_sha256"] for e in b["epochs"]]:
            raise ValueError(f"unequal sample order: {seed}")
        if a["training_samples"] != config["epochs"]*config["samples_per_epoch"]:
            raise ValueError("unexpected training budget")
        for j, arch in enumerate(ARCHITECTURES):
            run = selected[(arch,seed)]
            expected_name = f"{arch}-seed{seed}.pt"
            if run["research_weights"] != expected_name:
                raise ValueError("unexpected research weight filename")
            src = screen.parent / "research-weights" / expected_name
            if sha256(src) != run["research_weights_sha256"]:
                raise ValueError(f"research weight SHA256 mismatch: {src}")
            obj = torch.load(src, map_location="cpu", weights_only=True)
            expected = dict(format="architecture-research-v1", architecture=arch, seed=seed,
                            replay_sha256=config["replay_sha256"],
                            training_samples=run["training_samples"], training_steps=run["training_steps"],
                            validation=run["final_validation"],
                            indices_sha256=[e["indices_sha256"] for e in run["epochs"]])
            if any(obj.get(k) != v for k,v in expected.items()):
                raise ValueError(f"bad research checkpoint metadata: {src}")
            model = RussianDraughtsNet(blocks=int(arch.split("x")[0]),channels=64)
            model.load_state_dict(obj["model"], strict=True)
            output = destination / (expected_name.removesuffix(".pt")+".rdnn")
            if output.exists():
                raise FileExistsError(output)
            meta = export_rdnn(model, output, model_version=1+2*i+j, model_family=RESEARCH_FAMILY)
            reloaded = network_for_file(output)
            assert load_rdnn(reloaded, output) == meta
            assert all(torch.equal(v, reloaded.state_dict()[k]) for k,v in model.state_dict().items())
            records.append(dict(architecture=arch,seed=seed,source_sha256=run["research_weights_sha256"],
                                rdnn=output.name,sha256=sha256(output),family=f"{meta.model_family:016x}",
                                version=meta.model_version,crc=f"{meta.payload_crc32:08x}",weights=meta.weight_count))
    result = dict(screen_sha256=sha256(screen),replay_sha256=config["replay_sha256"],models=records)
    (destination/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    print(json.dumps(export_screen(args.screen,args.destination),indent=2))
