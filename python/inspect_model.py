from __future__ import annotations

import argparse
from model import RussianDraughtsNet
from model_io import load_rdnn, network_for_file

from project_version import print_banner

print_banner("model inspector")

ap = argparse.ArgumentParser()
ap.add_argument("model")
args = ap.parse_args()
model = network_for_file(args.model)
meta = load_rdnn(model, args.model)
print(f"model         : 0x{meta.model_family:016x}/{meta.model_version}")
print(f"weights       : {meta.weight_count}")
print(f"payload crc32 : {meta.payload_crc32:08x}")
