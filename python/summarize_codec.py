"""Compact, machine-readable summary of isolated codec benchmark logs."""
import argparse
import json
from pathlib import Path
import re


FIELDS = {
    "seconds": "Общее время",
    "games_hour": "Завершённых игр/час",
    "positions_sec": "Обучающих позиций/с",
    "nn_sec": "NN-оценок/с",
    "positions": "Обучающих позиций",
    "nn_positions": "Вычислено NN-позиций",
    "nn_batches": "Пакетных вычислений NN",
    "mean_batch": "Средний пакет NN",
    "mean_service_ms": "Среднее вычисление пакета",
    "mean_wait_ms": "Среднее ожидание запроса",
}


def summarize(path):
    row = {"run": path.stem}
    stage = {}
    peaks = {}
    coverage = dict(batches=0, positions=0, moves=0, request_bytes=0, reply_bytes=0)
    for line in path.read_text().splitlines():
        if line.startswith("AZ_BENCH_CONFIG "):
            config = dict(item.split("=", 1) for item in line.split()[1:])
            row["seed"] = int(config["seed"])
            row["codec"] = config["codec"]
            row["softmax"] = config["softmax"]
            for key in ("ipc", "expand", "head"):
                if key in config:
                    row[key] = config[key]
            row["profile_every"] = int(config["profile_every"])
        elif line.startswith("AZ_NN_PROFILE "):
            data = json.loads(line.removeprefix("AZ_NN_PROFILE "))
            for key in coverage:
                coverage[key] += data[key]
            for key in ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes"):
                if key in data:
                    peaks[key] = max(peaks.get(key, 0), data[key])
            for key, value in data["stage_ms"].items():
                stage[key] = stage.get(key, 0.0) + value
        elif line.startswith('{"games":'):
            row.update(json.loads(line))
        else:
            for key, title in FIELDS.items():
                m = re.match(r"\s*"+re.escape(title)+r"\s*:\s*([0-9.]+)", line)
                if m:
                    row[key] = float(m.group(1))
    if not {"published", "seconds", "nn_sec", "positions_sec"} <= row.keys():
        raise ValueError(f"missing result: {path}")
    if stage:
        total = sum(stage.values())
        row["profile"] = dict(**coverage, **peaks, stage_ms=stage,
                              stage_pct={k: 100*v/total for k, v in stage.items()},
                              service_covered_pct=100*coverage["batches"]/row["nn_batches"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    files = sorted(root.glob("selfplay-*.log"))
    if not files:
        raise ValueError("no self-play logs")
    result = dict(codec=json.loads((root/"codec.json").read_text()),
                  runs=[summarize(p) for p in files])
    path = root/"summary.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
