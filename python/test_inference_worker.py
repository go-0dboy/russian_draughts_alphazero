import contextlib
import io
import json
import struct
import numpy as np
from inference_worker import BatchProfile, STATE_BYTES, read_payload
from ipc_state_codec import COMPACT_STATE_BYTES, expand_compact


def test_worker():
    raw = struct.pack("<IB", 0, 0) + bytes(STATE_BYTES)
    raw += struct.pack("<IB", 2, 1) + bytes(STATE_BYTES) + struct.pack("<QQ", 1, 2)
    states, parts, counts, sides = read_payload(io.BytesIO(raw), 2)
    assert states.shape == (2, 41, 8, 8) and states.dtype == np.float32
    assert counts.tolist() == [0, 2] and sides.tolist() == [0, 1]
    assert np.concatenate(parts).tolist() == [1, 2]
    for malformed in (raw[:-1], struct.pack("<IB", 257, 0), struct.pack("<IB", 0, 2)):
        try:
            read_payload(io.BytesIO(malformed), 2)
            raise AssertionError("malformed payload accepted")
        except (ValueError, EOFError):
            pass
    compact = struct.pack("<IB", 0, 0) + bytes(COMPACT_STATE_BYTES)
    compact += struct.pack("<IB", 2, 1) + bytes(COMPACT_STATE_BYTES) + struct.pack("<QQ", 1, 2)
    words, parts, counts, sides = read_payload(io.BytesIO(compact), 2, "compact")
    assert words.shape == (2, 40) and counts.tolist() == [0, 2] and sides.tolist() == [0, 1]
    assert expand_compact(words)[:, 32].sum() == 64
    assert np.concatenate(parts).tolist() == [1, 2]
    for malformed in (compact[:-1], struct.pack("<IB", 257, 0), struct.pack("<IB", 0, 2)):
        try:
            read_payload(io.BytesIO(malformed), 2, "compact")
            raise AssertionError("malformed compact payload accepted")
        except (ValueError, EOFError):
            pass
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        p = BatchProfile(2, "vector", "cpu", "segmented")
        for _ in range(2):
            p.begin()
            p.mark("read")
            p.finish(2, 15)
    assert not out.getvalue()
    report = json.loads(err.getvalue().removeprefix("AZ_NN_PROFILE "))
    assert report["codec"] == "vector" and report["softmax"] == "segmented"
    assert report["positions"] == 4 and report["moves"] == 30
    assert report["request_bytes"] == 2*(4+2*(5+STATE_BYTES)+15*8)
    assert report["reply_bytes"] == 2*4*(6+15)
    assert report["stage_ms"]["read"] >= 0
    with contextlib.redirect_stderr(err := io.StringIO()):
        p = BatchProfile(1, "vector", "cpu", "segmented", "compact")
        p.begin()
        p.finish(2, 15)
    report = json.loads(err.getvalue().removeprefix("AZ_NN_PROFILE "))
    assert report["ipc"] == "compact" and report["request_bytes"] == 4+2*(5+COMPACT_STATE_BYTES)+15*8
    print("AZG1/AZG2 payload guards and stderr profile OK")


if __name__ == "__main__":
    test_worker()
