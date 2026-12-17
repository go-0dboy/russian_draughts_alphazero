from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from dataset_format import TrainingShard, TRAINING_FLAG_BOARD_POLICY_VALID, TRAINING_VALUE_UNSET


from project_version import print_banner

print_banner("replay stats")

def expand(items):
    paths = []
    for item in items:
        p = Path(item)
        paths.extend(p.rglob("*.rdz") if p.is_dir() else [p])
    return sorted({p.resolve() for p in paths})


ap = argparse.ArgumentParser(description="Validate and summarize immutable replay shards.")
ap.add_argument("dataset", nargs="+")
args = ap.parse_args()
paths = expand(args.dataset)
if not paths:
    raise SystemExit("no .rdz shards found")

samples = policies = completed = unset = valid = claims = visits = 0
versions = Counter()
max_moves = 0
for path in paths:
    with TrainingShard(path) as sh:
        versions[(sh.header.model_family, sh.header.model_version)] += 1
        samples += sh.header.sample_count
        policies += sh.header.policy_count
        for i in range(len(sh)):
            s = sh.raw_sample(i)
            completed += s.value != TRAINING_VALUE_UNSET
            unset += s.value == TRAINING_VALUE_UNSET
            valid += bool(s.policy_flags & TRAINING_FLAG_BOARD_POLICY_VALID)
            claims += s.claim_visits > 0
            max_moves = max(max_moves, s.policy_len)
            for p in sh.policies_for(s):
                visits += p.visits
print("shards        :", len(paths))
print("samples       :", samples)
print("policies      :", policies)
print("completed     :", completed)
print("unset         :", unset)
print("policy valid  :", valid)
print("claim samples :", claims)
print("max moves     :", max_moves)
print("board visits  :", visits)
print("source models :")
for (family, version), count in sorted(versions.items()):
    print(f"  0x{family:016x}/{version}: {count} shard(s)")
