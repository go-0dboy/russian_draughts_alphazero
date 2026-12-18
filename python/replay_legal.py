"""Delegate full Russian-draughts move legality to the authoritative Rust core."""
import shutil
import subprocess
from pathlib import Path


def validate_replay(paths):
    local = Path(__file__).resolve().parents[1] / "target/release/examples/rdz_validate"
    engine = shutil.which("rdz_validate") or (str(local) if local.is_file() else None)
    if not engine:
        raise RuntimeError("rdz_validate required: cargo build --release --example rdz_validate")
    names = [str(Path(p).resolve()) for p in paths]
    if not names or any("\n" in p or "\r" in p for p in names):
        raise ValueError("invalid replay path list")
    subprocess.run([engine], input="\n".join(names)+"\n", text=True, check=True)
