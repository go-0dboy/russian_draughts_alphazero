from training_budget import plan


def test_budget():
    old = (None, 425000, None, None, 1)
    new = (None, 47185, None, None, 2)
    a = plan([new], 2, 1, 256)
    b = plan([old,new], 2, 1, 256)
    assert a["steps"] == b["steps"] == 185
    assert a["samples"] == b["samples"] == 47185
    assert plan([new], 2, 0.5, 256)["samples"] == 23593
    assert plan([new], 2, 2, 256)["steps"] == 369
    for rows, ratio in [([old],1), ([new],0), ([new],float("nan")), ([(None,1,None,None,3)],1)]:
        try:
            plan(rows, 2, ratio, 256)
        except ValueError:
            continue
        raise AssertionError("bad budget accepted")
    print("fresh-data budget tests OK")


if __name__ == "__main__":
    test_budget()
