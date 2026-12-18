"""Linux process-group deadline for an entire automatic training stage."""
import os
import signal
import subprocess
import threading


def execute(cmd, log, env, cwd, timeout):
    if not 0 < timeout <= 7 * 86400:
        raise ValueError("invalid stage timeout")
    with log.open("a", buffering=1) as f:
        proc = subprocess.Popen(
            list(map(str, cmd)), cwd=cwd, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )
        expired = threading.Event()

        def kill_group():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        def deadline():
            expired.set()
            kill_group()

        timer = threading.Timer(timeout, deadline)
        timer.daemon = True
        timer.start()
        try:
            last = ""
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
                last = line
            code = proc.wait()
            timer.cancel()
            timer.join()
            if expired.is_set():
                raise RuntimeError(f"stage exceeded {timeout}s: {cmd[0]}, see {log}")
            if code:
                raise RuntimeError(f"command exited {code}, see {log}")
            return last
        except BaseException:
            kill_group()
            raise
        finally:
            timer.cancel()
            timer.join()
            proc.stdout.close()
            # A process group may contain grandchildren after its leader exits.
            # Kill remaining members on failure; no retry or state publication.
            if proc.poll() is None:
                kill_group()
                proc.wait()
