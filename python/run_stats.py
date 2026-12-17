from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from project_version import print_banner

print_banner("run stats")

ap = argparse.ArgumentParser(description="Summarize self-play run journals, including non-published games.")
ap.add_argument("path", nargs="+", help="run/worker directory, games.tsv, or replay root")
args = ap.parse_args()
logs = []
for item in args.path:
    p = Path(item)
    if p.is_dir():
        logs.extend(p.rglob("games.tsv"))
    elif p.name == "games.tsv":
        logs.append(p)
logs = sorted({p.resolve() for p in logs})
if not logs:
    raise SystemExit("no games.tsv journals found")
status = Counter(); outcomes = Counter(); total = 0; samples = policies = 0
for log in logs:
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 9:
            raise SystemExit(f"malformed journal row in {log}: {line}")
        total += 1
        status[parts[2]] += 1
        outcomes[parts[3]] += 1
        samples += int(parts[5])
        policies += int(parts[6])
print("journals       :", len(logs))
print("attempted games:", total)
print("samples        :", samples)
print("policies       :", policies)
print("statuses       :")
for k,v in status.most_common(): print(f"  {k}: {v} ({v/max(1,total):.2%})")
print("outcomes       :")
for k,v in outcomes.most_common(): print(f"  {k}: {v}")
