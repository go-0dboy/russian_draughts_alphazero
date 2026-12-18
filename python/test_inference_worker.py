import contextlib
import io
import json
import struct
import numpy as np
from inference_worker import BatchProfile, STATE_BYTES, read_payload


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
    print("AZG1 payload guard and stderr profile OK")


if __name__ == "__main__":
    test_worker()
