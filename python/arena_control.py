"""Fixed-size paired matches. Each random opening is one observation."""
import math
import shutil


def assess(result, requested):
    bins = result["pentanomial"]
    n = result["pairs"]
    counts = [result[k] for k in ("pairs","requested_pairs","wins","draws","losses","aborted")]
    if type(requested) is not int or requested <= 0 or any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("invalid counts")
    if (len(bins) != 5 or any(type(x) is not int or x < 0 for x in bins)
            or sum(bins) != n or not 0 < n <= requested
            or result["requested_pairs"] != requested
            or not requested-n <= result["aborted"] <= 2*(requested-n)
            or result["wins"] + result["draws"] + result["losses"] != 2*n):
        raise ValueError("invalid paired arena report")
    # Bins 0/1/3/4 uniquely determine LL, LD, WD, WW. Only bin 2
    # can be either WL or DD. Equal points alone do not prove consistency.
    wl = result["wins"] - 2*bins[4] - bins[3]
    if (not 0 <= wl <= bins[2]
            or result["losses"] != 2*bins[0] + bins[1] + wl
            or result["draws"] != bins[1] + bins[3] + 2*(bins[2]-wl)):
        raise ValueError("game outcomes cannot produce reported pentanomial")
    units = sum(i*x for i, x in enumerate(bins))
    if units != 2*result["wins"] + result["draws"]:
        raise ValueError("inconsistent game outcomes")
    score = units / (4*n)
    if not math.isclose(score, result["score"]):
        raise ValueError("inconsistent arena score")
    # Hoeffding, two-sided 95% per fixed match. Bound missing pairs by [0,1].
    radius = math.sqrt(math.log(40)/(2*requested))
    low = max(0., units/(4*requested) - radius)
    high = min(1., (units/4 + requested-n)/requested + radius)
    elo = 400*math.log10(score/(1-score)) if 0 < score < 1 else None
    return dict(low=low, high=high, elo=elo, promote=low > .5 and n >= .95*requested)


def check_space(home, reserve):
    if shutil.disk_usage(home).free < reserve * 2**30:
        raise RuntimeError(f"Свободного места меньше {reserve} ГиБ")


def prune(home, active, latest):
    # Only finished replay chunks belonging to this loop. Keep two recent generations.
    for folder in home.glob("v[0-9]*"):
        if (folder.is_symlink() or not folder.name[1:].isdigit()
                or int(folder.name[1:]) >= latest-1 or not (folder/"generation.json").is_file()):
            continue
        for part in folder.glob("part[0-9]*"):
            if (part.is_symlink() or not part.name[4:].isdigit()
                    or str(part.relative_to(home.parent)) in active):
                continue
            if (part/"summary.json").is_file():
                shutil.rmtree(part)
