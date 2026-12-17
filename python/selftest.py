from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from model import RussianDraughtsNet
from model_io import export_rdnn, load_rdnn

from project_version import print_banner

print_banner("Python model selftest")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="../models/bootstrap_a2_v1.rdnn")
args = ap.parse_args()
source = Path(args.model)
model = RussianDraughtsNet()
meta = load_rdnn(model, source)
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "roundtrip.rdnn"
    export_rdnn(model, out, meta.model_version, meta.model_family)
    if out.read_bytes() != source.read_bytes():
        raise SystemExit("RDNN roundtrip mismatch")
print("RDNN roundtrip: OK")
print(f"model: 0x{meta.model_family:016x}/{meta.model_version}, weights={meta.weight_count}, crc32={meta.payload_crc32:08x}")
