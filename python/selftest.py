from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import struct
from model_io import export_rdnn, load_rdnn, network_for_file, FORMAT_VERSION

from project_version import print_banner

print_banner("Python model selftest")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="../models/bootstrap_a2_v1.rdnn")
args = ap.parse_args()
source = Path(args.model)
model = network_for_file(source)
meta = load_rdnn(model, source)
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "roundtrip.rdnn"
    export_rdnn(model, out, meta.model_version, meta.model_family)
    expected = bytearray(source.read_bytes())
    struct.pack_into("<H", expected, 8, FORMAT_VERSION)
    if out.read_bytes() != expected or load_rdnn(network_for_file(out), out) != meta:
        raise SystemExit("RDNN roundtrip mismatch")
print("RDNN roundtrip: OK")
print(f"model: 0x{meta.model_family:016x}/{meta.model_version}, weights={meta.weight_count}, crc32={meta.payload_crc32:08x}")
