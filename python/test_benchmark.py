import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from benchmark import compare_batches, cases, digest, engine, evaluate, spec


def test_benchmark(repo=None):
    assert spec([1, 3, 17]) == "2:4:1,5"
    root = [4095, 4293918720, 0, 0]
    moves = [[8, 12, 0]]
    gid = hashlib.sha256(json.dumps([root, moves], separators=(",", ":")).encode()).hexdigest()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        path = folder / "reference.games.jsonl"
        path.write_text(json.dumps(dict(root=root, moves=moves, game_id=gid)) + "\n")
        for seed in range(10000):
            bucket = int(hashlib.sha256(f"corpus-v2/1:{seed}:{gid}".encode()).hexdigest()[:16], 16)%100
            if 85 <= bucket < 90:
                break
        manifest = dict(format="corpus-v2/1", seed=seed, files={path.name: digest(path)})
        (folder / "manifest.json").write_text(json.dumps(manifest))
        _, data = cases(folder, "reference", 0, 1)
        assert data == {(): "9:13:-"}
        for bad in ("arena", "reference"):
            other = folder / (bad + ".games.jsonl")
            other.write_bytes(path.read_bytes())
            manifest["files"][other.name] = digest(other) if bad == "arena" else "bad"
            (folder / "manifest.json").write_text(json.dumps(manifest))
            try:
                cases(folder, bad, 0, 1)
            except ValueError:
                continue
            raise AssertionError(bad)
    with patch("benchmark.match", side_effect=[1, None, 1, 0.5]):
        result = evaluate(None, True, [(), ()], 10)
        assert result["score"] == 0.75 and result["excluded_pairs"] == 1
    # Two short games with reversed active engines, same opening.
    nn = Mock(side_effect=["ok", "live", "bestmove 9:13:-", "ok", "white",
                           "ok", "live", "ok", "white"])
    classic = Mock(side_effect=["ok", "ok", "ok", "bestmove 9:13:- score 3", "ok"])
    result = evaluate(nn, classic, [()], 100)
    assert result["pentanomial"] == [0, 0, 1, 0, 0]
    assert [c.args[0] for c in classic.call_args_list] == [
        "new", "play 9 13 -", "new", "go nodes 100 64", "play 9 13 -"]
    single = Mock(side_effect=["ok", "live", "moves 9:13:- 9:14:-", "profile 9:13:- 0.25 9:13:-=3 9:14:-=1"])
    batched = Mock(side_effect=["ok", "profile 9:14:- -0.25 9:14:-=4 9:13:-=0"])
    metrics = compare_batches(single, batched, data, 5)
    assert metrics["changed"] == 1 and metrics["reference_hits"] == [1, 0]
    assert metrics["mean_visit_tv"] == .75 and metrics["mean_abs_value_delta"] == .5
    if repo:
        with engine([repo/"target/debug/examples/nn_bench", repo/"models/bootstrap_a2_v1.rdnn", "16"],
                    "ready nn-bench/1") as nn:
            assert evaluate(nn, None, data, 10)["tested"] == 1
            assert nn("play 9:13:-") == "ok"
            assert nn("status") == "live"
            with engine([repo/"target/debug/examples/nn_bench", repo/"models/bootstrap_a2_v1.rdnn",
                         "16", "1"], "ready nn-bench/1") as one:
                result = compare_batches(one, nn, data, 16)
                assert result["tested"] == 1
                print("batch audit", result)
    print("benchmark OK")


if __name__ == "__main__":
    test_benchmark()
