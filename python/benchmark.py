"""Read-only corpus-v2 evaluation on Linux. No replay or trainer imports."""
import argparse
import hashlib
import json
import select
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def spec(move):
    a, b, mask = move
    if not (0 <= a < 32 and 0 <= b < 32 and 0 <= mask < 2**32):
        raise ValueError(move)
    taken = ",".join(str(i+1) for i in range(32) if mask >> i & 1)
    return f"{a+1}:{b+1}:{taken or '-'}"


def cases(folder, role, ply, limit):
    manifest = json.loads((folder / "manifest.json").read_text())
    lo = {"reference": 85, "arena": 90}[role]
    path = folder / (role + ".games.jsonl")
    checksum = digest(path)
    if manifest["format"] != "corpus-v2/1" or manifest["files"][path.name] != checksum:
        raise ValueError("invalid corpus manifest or checksum")
    chosen = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            root, moves = row["root"], row["moves"]
            gid = hashlib.sha256(json.dumps([root, moves], separators=(",", ":")).encode()).hexdigest()
            key = f"corpus-v2/1:{manifest['seed']}:{gid}".encode()
            bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
            if gid != row["game_id"] or not lo <= bucket < lo+5:
                raise ValueError("wrong game identity or partition")
            if root != [4095, 4293918720, 0, 0] or len(moves) <= ply:
                continue
            prefix = tuple(map(spec, moves[:ply]))
            if len(chosen) < limit:
                chosen.setdefault(prefix, spec(moves[ply]))
    if not chosen:
        raise ValueError("no eligible openings")
    return checksum, chosen


@contextmanager
def engine(args, greeting):
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(command=None):
        if command:
            print(command, file=p.stdin, flush=True)
        if not select.select([p.stdout], [], [], 120)[0]:
            raise TimeoutError(command)
        line = p.stdout.readline().strip()
        if not line or line.startswith("error"):
            raise RuntimeError((command, line, p.poll()))
        return line

    try:
        if greeting not in ask():
            raise RuntimeError("wrong engine protocol")
        yield ask
    finally:
        if p.poll() is None:
            p.terminate()
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdin.close()
        p.stdout.close()


def ok(answer):
    if answer != "ok":
        raise RuntimeError(answer)


def play(nn, classic, move):
    ok(nn("play " + move))
    if classic:
        ok(classic("play " + move.replace(":", " ")))


def start(nn, classic, opening):
    ok(nn("new"))
    if classic:
        ok(classic("new"))
    for move in opening:
        play(nn, classic, move)


def match(nn, classic, opening, color, nodes):
    start(nn, classic, opening)
    for ply in range(len(opening), 257):
        status = nn("status")
        if status == "unknown":
            return None
        if status == "draw":
            return 0.5
        if status in ("white", "black"):
            return int(status == ("white", "black")[color])
        if status != "live":
            raise RuntimeError(status)
        if ply == 256:
            return None
        parts = (nn("go") if ply % 2 == color else classic(f"go nodes {nodes} 64")).split()
        if parts[0] == "adjudication":
            return None
        if parts[0] in ("claim", "claim_move"):
            ok(nn(" ".join(parts[:1 if parts[0] == "claim" else 2])))
            return 0.5
        if parts[0] != "bestmove":
            raise RuntimeError(parts)
        play(nn, classic, parts[1])


def evaluate(nn, classic, data, nodes):
    if classic is None:
        forced = hits = tested = skipped = 0
        for opening, target in data.items():
            start(nn, None, opening)
            if nn("status") != "live":
                skipped += 1
                continue
            legal = nn("legal").split()[1:]
            if target not in legal:
                raise ValueError((opening, target))
            if len(legal) == 1:
                forced += 1
                continue
            hits += nn("go") == "bestmove " + target
            tested += 1
        return dict(forced=forced, skipped=skipped, tested=tested, hits=hits,
                    agreement=hits/tested if tested else None)
    bins = [0]*5
    excluded = 0
    for opening in data:
        pair = [match(nn, classic, opening, side, nodes) for side in range(2)]
        if None in pair:
            excluded += 1
        else:
            bins[int(2*sum(pair))] += 1
    count = sum(bins)
    return dict(pentanomial=bins, excluded_pairs=excluded, pairs=count,
                score=sum(i*n for i, n in enumerate(bins))/(4*count) if count else None)


def profile(nn, simulations):
    tag, best, value, *entries = nn("profile").split()
    counts = {k: int(v) for k, v in (entry.split("=") for entry in entries)}
    if (tag != "profile" or len(entries) != len(counts) or best not in counts
            or min(counts.values()) < 0 or sum(counts.values()) != simulations-1
            or counts[best] != max(counts.values()) or not -1.00001 <= float(value) <= 1.00001):
        raise ValueError("invalid search profile")
    return best, float(value), counts


def compare_batches(single, batched, data, simulations):
    tested = changed = skipped = hits1 = hits8 = 0
    tv = delta = 0.0
    for opening, target in data.items():
        for nn in (single, batched):
            start(nn, None, opening)
        if single("status") != "live":
            skipped += 1
            continue
        legal = single("legal").split()[1:]
        if target not in legal:
            raise ValueError("illegal reference move")
        if len(legal) < 2:
            skipped += 1
            continue
        a, va, pa = profile(single, simulations)
        b, vb, pb = profile(batched, simulations)
        if pa.keys() != pb.keys() or not set(legal).issubset(pa):
            raise ValueError("different root actions")
        tested += 1
        hits1 += a == target
        hits8 += b == target
        changed += a != b
        tv += sum(abs(pa[m]-pb[m]) for m in pa)/(2*(simulations-1))
        delta += abs(va-vb)
    return dict(batches=[1, 8], tested=tested, skipped=skipped, changed=changed,
                reference_hits=[hits1, hits8], mean_visit_tv=tv/tested if tested else None,
                mean_abs_value_delta=delta/tested if tested else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--nn", type=Path, default=Path("target/release/examples/nn_bench"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--classic", type=Path)
    mode.add_argument("--compare-batches", action="store_true")
    p.add_argument("--nodes", type=int, default=100000)
    p.add_argument("--sims", type=int, default=800)
    p.add_argument("--ply", type=int)
    p.add_argument("--limit", type=int, default=100)
    a = p.parse_args()
    role = "arena" if a.classic else "reference"
    ply = a.ply if a.ply is not None else (4 if a.classic else 12)
    if min(a.limit, a.nodes) < 1 or not 2 <= a.sims <= 2048 or not 0 <= ply < 256:
        p.error("invalid budget")
    checksum, data = cases(a.corpus, role, ply, a.limit)
    report = dict(role=role, ply=ply, openings=len(data), corpus_sha256=checksum,
                  model_sha256=digest(a.model), nn_sha256=digest(a.nn), sims=a.sims)
    with ExitStack() as stack:
        nn = stack.enter_context(engine([a.nn.resolve(), a.model, str(a.sims)], "ready nn-bench/1"))
        classic = None
        if a.classic:
            report.update(classic_sha256=digest(a.classic), nodes=a.nodes)
            classic = stack.enter_context(engine([a.classic.resolve()], "protocol rd-classic/1"))
        if a.compare_batches:
            single = stack.enter_context(engine([a.nn.resolve(), a.model, str(a.sims), "1"], "ready nn-bench/1"))
            report.update(compare_batches(single, nn, data, a.sims))
        else:
            report.update(evaluate(nn, classic, data, a.nodes))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
