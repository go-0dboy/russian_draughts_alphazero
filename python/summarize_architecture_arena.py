"""Aggregate paired arena and matched full selfplay, never promote a research model."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

from summarize_codec import summarize


def last_json(path):
    for line in reversed(path.read_text().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise ValueError(f"missing result: {path}")


def summary(root):
    manifest = json.loads((root/"models/manifest.json").read_text())
    settings = json.loads((root/"settings.json").read_text())
    models = {(m["seed"],m["architecture"]): m for m in manifest["models"]}
    seeds = sorted({s for s,a in models})
    arena, speed = [], []
    for i, seed in enumerate(seeds):
        path = root/f"arena-seed{seed}.log"
        row = last_json(path)
        if (row["a_crc"] != models[seed,"4x64"]["crc"]
                or row["b_crc"] != models[seed,"6x64"]["crc"]
                or row["requested_pairs"] != settings["pairs"]
                or sum(row["pentanomial"]) != row["pairs"]
                or row["wins"]+row["draws"]+row["losses"] != 2*row["pairs"]):
            raise ValueError(f"incorrect paired result: {path}")
        elapsed = re.search(r"Общее время\s*:\s*([0-9.]+)",path.read_text())
        row.update(seed=seed,opening_seed=settings["opening_seed"]+i,seconds=float(elapsed[1]))
        arena.append(row)
        for arch in ("4x64","6x64"):
            r = summarize(root/f"selfplay-{arch}-seed{seed}.log")
            if r["games"]!=settings["games"] or r["errors"]!=0:
                raise ValueError(f"invalid selfplay result for {arch}/{seed}")
            r.update(architecture=arch,seed=seed,game_seed=settings["game_seed"]+i)
            speed.append(r)
    pent = [sum(r["pentanomial"][i] for r in arena) for i in range(5)]
    n=sum(pent)
    requested=sum(r["requested_pairs"] for r in arena)
    total_score=sum(i/4*p for i,p in enumerate(pent))
    # Missing pairs NOT draws. Worst-case range across requested pairs, plus
    # conservative fixed-sample Hoeffding interval for bounded pair scores.
    # This is conditional on the three tested networks, not uncertainty over
    # future training seeds; opening sampling is not a GM-strength test.
    radius=math.sqrt(math.log(40)/(2*requested))
    aggregate=dict(pairs=n,requested_pairs=requested,
                   wins=sum(r["wins"] for r in arena),draws=sum(r["draws"] for r in arena),
                   losses=sum(r["losses"] for r in arena),aborted_games=sum(r["aborted"] for r in arena),
                   pentanomial=pent,score=total_score/n if n else None,
                   missing_pair_score_range=[total_score/requested,(total_score+requested-n)/requested],
                   conservative_95_range=[max(0,total_score/requested-radius),
                                          min(1,(total_score+requested-n)/requested+radius)])
    throughput={}
    for arch in ("4x64","6x64"):
        rows=[r for r in speed if r["architecture"]==arch]
        throughput[arch]={k:statistics.mean(r[k] for r in rows) for k in ("positions_sec","nn_sec","games_hour","mean_batch")}
        throughput[arch].update(published=sum(r["published"] for r in rows),
                                attempted=sum(r["games"] for r in rows))
    return dict(settings=settings,models=manifest,arena=arena,aggregate=aggregate,selfplay=speed,throughput=throughput)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    result=summary(args.root)
    out=args.root/"summary.json"
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(out.read_text())
