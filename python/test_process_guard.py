import os
import sys
import tempfile
import time
from pathlib import Path
from process_guard import execute


def test_process_guard():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        log = root / "log"
        assert execute([sys.executable, "-c", "print('done')"], log, os.environ, root, 3) == "done\n"
        start = time.monotonic()
        # A child which writes nothing and a descendant holding stdout open.
        cmd = [sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);time.sleep(60)"]
        try:
            execute(cmd, log, os.environ, root, 0.2)
            raise AssertionError("hung stage accepted")
        except RuntimeError as err:
            assert "exceeded" in str(err), err
        assert time.monotonic() - start < 5
    print("stage process-group deadline OK")


if __name__ == "__main__":
    test_process_guard()
