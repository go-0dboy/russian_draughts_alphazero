from dataset_format import TrainingShard
from durable_io import atomic_write
import tempfile
from pathlib import Path


def main():
    key = 4095 | (4293918720 << 32)
    TrainingShard._validate_packed_move((8 << 37) | (12 << 32), key)
    # a3-c3, backwards man, occupied destination.
    for move in ((8 << 37) | (9 << 32), (8 << 37) | (4 << 32), (8 << 37) | (5 << 32)):
        try:
            TrainingShard._validate_packed_move(move, key)
            raise AssertionError("invalid quiet action accepted")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"state"
        atomic_write(path, lambda p: p.write_text("original"))
        def fail(p):
            p.write_text("partial")
            raise RuntimeError("interrupted")
        try:
            atomic_write(path, fail)
        except RuntimeError:
            pass
        assert path.read_text() == "original" and list(path.parent.iterdir()) == [path]
    print("quiet geometry and atomic writes OK")


if __name__ == "__main__":
    main()
