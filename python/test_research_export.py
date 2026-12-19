"""Generate nonzero deterministic RDNN fixtures; test research-only export guards."""
import json
import sys
from pathlib import Path
import tempfile

import torch

from model import RussianDraughtsNet, initialize_bootstrap
from export_research import ARCHITECTURES, RESEARCH_FAMILY, export_screen, sha256
from model_io import load_rdnn, network_for_file


def test(root):
    root.mkdir(parents=True,exist_ok=True)
    (root/"research-weights").mkdir()
    runs = []
    seed = 42
    for arch in ARCHITECTURES:
        model = RussianDraughtsNet(blocks=int(arch.split("x")[0]))
        initialize_bootstrap(model, seed)
        name = f"{arch}-seed{seed}.pt"
        path = root/"research-weights"/name
        obj = dict(format="architecture-research-v1",architecture=arch,seed=seed,
                   replay_sha256="fixture",training_samples=32,training_steps=1,
                   validation={"loss":1.0},indices_sha256=["fixture-order"],model=model.state_dict())
        torch.save(obj,path)
        runs.append(dict(architecture=arch,seed=seed,training_samples=32,training_steps=1,
                         final_validation=obj["validation"],epochs=[dict(indices_sha256="fixture-order")],
                         research_weights=name,research_weights_sha256=sha256(path)))
    screen = root/"summary.json"
    d = dict(config=dict(seed=seed,repeats=1,epochs=1,samples_per_epoch=32,replay_sha256="fixture"),runs=runs)
    screen.write_text(json.dumps(d))
    result = export_screen(screen,root/"models")
    for record in result["models"]:
        path = root/"models"/record["rdnn"]
        net = network_for_file(path)
        meta = load_rdnn(net,path)
        assert meta.model_family == RESEARCH_FAMILY
        assert meta.weight_count == (346628 if record["architecture"]=="4x64" else 494340)
    # Altering either provenance or sample permutations must fail closed.
    d["runs"][0]["research_weights_sha256"]="0"*64
    screen.write_text(json.dumps(d))
    try:
        export_screen(screen,root/"bad")
    except ValueError as e:
        assert "SHA256 mismatch" in str(e)
    else:
        raise AssertionError("accepted wrong weight digest")
    d["runs"][0]["research_weights_sha256"]=sha256(root/"research-weights"/d["runs"][0]["research_weights"])
    d["runs"][0]["epochs"][0]["indices_sha256"]="wrong"
    screen.write_text(json.dumps(d))
    try:
        export_screen(screen,root/"bad-order")
    except ValueError as e:
        assert "sample order" in str(e)
    else:
        raise AssertionError("accepted unequal sample order")
    print("research export: exact roundtrip, isolated family, provenance guards OK")


if __name__=="__main__":
    if len(sys.argv)>1:
        test(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
