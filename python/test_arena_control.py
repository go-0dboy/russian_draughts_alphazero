import tempfile
from pathlib import Path
from arena_control import assess, check_space, prune


def test_control():
    for wins, losses, draws, expected in [(100,0,0,True),(0,100,0,False),
                                           (0,0,100,False),(90,0,0,False),(55,45,0,False)]:
        n = wins + losses + draws
        report = dict(pentanomial=[losses,0,draws,0,wins], pairs=n, requested_pairs=100,
                      aborted=100-n, wins=2*wins, losses=2*losses, draws=2*draws,
                      score=(wins+draws/2)/n)
        assert assess(report,100)["promote"] == expected
    report["score"] = 0
    try:
        assess(report,100)
        raise AssertionError("inconsistent score accepted")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)/"auto"
        for v in range(3,7):
            part = home/f"v{v:06}"/"part00000000"
            part.mkdir(parents=True)
            (part/"summary.json").touch()
            (part.parent/"generation.json").touch()
        prune(home, ["auto/v000004/part00000000"], 6)
        assert not (home/"v000003/part00000000").exists()
        assert len(list(home.glob("v*/part*"))) == 3
        try:
            check_space(home, 10**12)
            raise AssertionError("disk guard failed")
        except RuntimeError:
            pass
    print("arena selection, rotation and disk guard OK")


if __name__ == "__main__":
    test_control()
