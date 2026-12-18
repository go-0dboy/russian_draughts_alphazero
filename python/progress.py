"""Read only committed generations. No torch or checkpoint deserialization."""
import json
import math
import sys
from pathlib import Path

from arena_control import assess


def elo(score):
    return 400 * math.log10(score/(1-score)) if 0 < score < 1 else None


def comparison(report):
    result = report["result"]
    stats = assess(result, result["requested_pairs"])
    return dict(opponent=report["opponent"], simulations=report["simulations"],
                pairs=result["pairs"], requested=result["requested_pairs"],
                score=result["score"], delta_elo=stats["elo"],
                elo95=[elo(stats["low"]), elo(stats["high"])],
                signal=("down" if stats["high"] < .5 else
                        "up" if stats["low"] > .5 else "uncertain"))


def build(home):
    current = json.loads((home/"state.json").read_text())
    rows = []
    streak = 0
    first = 2 if current["config"]["bootstrap"] else 3
    for v in range(first, current["latest"]+1):
        folder = home/f"v{v:06}"
        state = json.loads((folder/"generation.json").read_text()) if v != current["latest"] else current
        if state["latest"] != v:
            raise ValueError("generation mismatch")
        row = dict(version=v, champion=state["champion"], budget=state["budget"], **state["performance"])
        if state.get("pending_pairs"):
            row["pending"] = True
        elif state.get("evaluated"):
            for key, filename in (("arena", "arena.json"), ("parent", "parent.json")):
                if key == "parent" and row["arena"]["opponent"] == v-1:
                    row[key] = row["arena"]
                    break
                report = json.loads((folder/filename).read_text())
                if report["candidate"] != v or (key == "parent" and report["opponent"] != v-1):
                    raise ValueError("arena identity mismatch")
                row[key] = comparison(report)
            streak = 0 if state["champion"] == v else streak+1
            row["parent_regression"] = row["parent"]["signal"] == "down"
        row["checks_without_promotion"] = streak
        row["plateau_watch"] = streak >= 3
        rows.append(row)
    return dict(latest=current["latest"], champion=current["champion"], history=rows)


def label(value, default):
    return default if value is None else f"{value:+.0f}"


def display(row):
    print(f"v{row['version']}  {row['device']}  {row['games_hour']:.0f} партий/ч  "
          f"{row['samples_sec']:.1f} примеров/с  {row['loss_kind']} loss {row['loss']:.5f}")
    if row.get("pending"):
        print("  Ожидается арена")
    for key in ("arena", "parent"):
        if key not in row or (key == "parent" and row[key] == row["arena"]):
            continue
        m = row[key]
        lo, hi = m["elo95"]
        print(f"  против v{m['opponent']}  {m['pairs']}/{m['requested']} пар  "
              f"{m['score']:.1%}  ΔElo {label(m['delta_elo'], '—')}  "
              f"95% [{label(lo, '−∞')}, {label(hi, '+∞')}]")
    if row.get("parent_regression"):
        print("  Предупреждение — результат ниже родительской сети")
    if row["plateau_watch"]:
        print(f"  Проверок без смены чемпиона — {row['checks_without_promotion']}")


if __name__ == "__main__":
    report = build(Path(sys.argv[1]))
    for item in report["history"]:
        display(item)
    print(f"Чемпион v{report['champion']}")
