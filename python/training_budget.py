"""Budget is measured in sampled training positions per fresh train position."""
import math


def plan(train, source, ratio, batch):
    if not math.isfinite(ratio) or ratio <= 0 or batch <= 0:
        raise ValueError("invalid replay ratio or batch size")
    if any(row[4] > source for row in train):
        raise ValueError("future model in replay")
    fresh = sum(row[1] for row in train if row[4] == source)
    if not fresh:
        raise ValueError("no fresh training positions")
    samples = math.ceil(fresh * ratio)
    return dict(source=source, ratio=ratio, fresh=fresh, window=sum(row[1] for row in train),
                samples=samples, steps=(samples + batch - 1)//batch, batch=batch)
