from progress import comparison, display


def test_progress():
    for wins in (0, 100, 200):
        result = dict(pairs=100, requested_pairs=100, wins=wins, losses=200-wins,
                      draws=0, aborted=0, score=wins/200,
                      pentanomial=[100-wins//2, 0, 0, 0, wins//2])
        m = comparison(dict(result=result, opponent=1, simulations=800))
        assert m["signal"] == {0:"down", 100:"uncertain", 200:"up"}[wins]
        assert (m["delta_elo"] is None) == (wins != 100)
        lo, hi = m["elo95"]
        if wins == 200:
            assert hi is None and 320 < lo < 323
        elif wins == 0:
            assert lo is None and -323 < hi < -320
        else:
            assert lo < 0 < hi and m["delta_elo"] == 0
        display(dict(version=2, arena=m, parent=m, device="cpu", games_hour=1,
                     samples_sec=1, loss_kind="val", loss=2, plateau_watch=False))


if __name__ == "__main__":
    test_progress()
