from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import (
    CHANNELS, INPUT_PLANES, POLICY_FEATURES, POLICY_HIDDEN, RESIDUAL_BLOCKS,
    VALUE_HIDDEN, PLAYABLE_CELLS, RussianDraughtsNet,
)
from model_io import export_rdnn
from project_version import print_banner

OLD_ARCHITECTURE_ID = 1
OLD_CHANNELS = 32
OLD_BLOCKS = 4
OLD_VALUE_HIDDEN = 64
OLD_POLICY_HIDDEN = 64
OLD_POLICY_FEATURES = 232
HEADER_SIZE = 64
MAGIC = b"RDZNN001"


class LegacyResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(OLD_CHANNELS, OLD_CHANNELS, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(OLD_CHANNELS, OLD_CHANNELS, 3, padding=1, bias=True)

    def forward(self, x):
        y = F.relu(self.conv1(x))
        y = self.conv2(y)
        return F.relu(x + y)


class LegacyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(INPUT_PLANES, OLD_CHANNELS, 3, padding=1, bias=True)
        self.blocks = nn.ModuleList([LegacyResidualBlock() for _ in range(OLD_BLOCKS)])
        self.value_fc1 = nn.Linear(OLD_CHANNELS, OLD_VALUE_HIDDEN)
        self.value_fc2 = nn.Linear(OLD_VALUE_HIDDEN, 3)
        self.policy_fc1 = nn.Linear(OLD_POLICY_FEATURES, OLD_POLICY_HIDDEN)
        self.policy_fc2 = nn.Linear(OLD_POLICY_HIDDEN, 1)

    def forward(self, states, owners, from_sq, to_sq, capmask, meta):
        x = F.relu(self.stem(states))
        for block in self.blocks:
            x = block(x)
        cells = PLAYABLE_CELLS.to(x.device)
        flat = x.flatten(2)
        playable = flat.index_select(2, cells)
        global_feat = playable.mean(dim=2)
        value_logits = self.value_fc2(F.relu(self.value_fc1(global_feat)))
        if owners.numel() == 0:
            return value_logits, x.new_empty((0,))
        move_playable = playable.index_select(0, owners)
        gather_from = from_sq.view(-1, 1, 1).expand(-1, OLD_CHANNELS, 1)
        gather_to = to_sq.view(-1, 1, 1).expand(-1, OLD_CHANNELS, 1)
        from_feat = move_playable.gather(2, gather_from).squeeze(2)
        to_feat = move_playable.gather(2, gather_to).squeeze(2)
        cap_count = capmask.sum(dim=1, keepdim=True).clamp_min(1.0)
        captured_feat = (move_playable * capmask.unsqueeze(1)).sum(dim=2) / cap_count
        move_global = global_feat.index_select(0, owners)
        policy_features = torch.cat([
            move_global, from_feat, to_feat, captured_feat,
            F.one_hot(from_sq, 32).to(x.dtype),
            F.one_hot(to_sq, 32).to(x.dtype), capmask, meta,
        ], dim=1)
        policy_logits = self.policy_fc2(F.relu(self.policy_fc1(policy_features))).squeeze(1)
        return value_logits, policy_logits


def legacy_tensors(model: LegacyNet):
    yield model.stem.weight; yield model.stem.bias
    for block in model.blocks:
        yield block.conv1.weight; yield block.conv1.bias
        yield block.conv2.weight; yield block.conv2.bias
    yield model.value_fc1.weight; yield model.value_fc1.bias
    yield model.value_fc2.weight; yield model.value_fc2.bias
    yield model.policy_fc1.weight; yield model.policy_fc1.bias
    yield model.policy_fc2.weight; yield model.policy_fc2.bias


def load_legacy(path: Path) -> tuple[LegacyNet, int, int]:
    data = path.read_bytes()
    if len(data) < HEADER_SIZE or data[:8] != MAGIC:
        raise ValueError("not an RDZNN001 file")
    version, header_size, arch, planes, channels, blocks, vhidden, phidden, pfeatures, _ = struct.unpack_from("<10H", data, 8)
    if (version, header_size, arch, planes, channels, blocks, vhidden, phidden, pfeatures) != (
        1, HEADER_SIZE, OLD_ARCHITECTURE_ID, INPUT_PLANES, OLD_CHANNELS, OLD_BLOCKS,
        OLD_VALUE_HIDDEN, OLD_POLICY_HIDDEN, OLD_POLICY_FEATURES,
    ):
        raise ValueError("source is not the legacy 32x4 architecture")
    count, = struct.unpack_from("<I", data, 28)
    family, model_version = struct.unpack_from("<QQ", data, 32)
    crc, = struct.unpack_from("<I", data, 48)
    payload = data[HEADER_SIZE:]
    if len(payload) != count * 4 or (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("legacy payload size/CRC mismatch")
    values = np.frombuffer(payload, dtype="<f4")
    model = LegacyNet()
    offset = 0
    with torch.no_grad():
        for tensor in legacy_tensors(model):
            n = tensor.numel()
            tensor.copy_(torch.from_numpy(values[offset:offset+n].copy().reshape(tuple(tensor.shape))))
            offset += n
    if offset != count:
        raise ValueError(f"legacy weight count mismatch: consumed {offset}, header {count}")
    return model, family, model_version


def duplicate_conv(old_w: torch.Tensor, new_w: torch.Tensor) -> None:
    # Duplicate every input/output channel. Dividing each duplicated input
    # connection by two preserves the old convolution exactly (up to f32 sum order).
    new_w.zero_()
    for oc in range(OLD_CHANNELS):
        for ic in range(OLD_CHANNELS):
            half = old_w[oc, ic] * 0.5
            new_w[2*oc, 2*ic].copy_(half)
            new_w[2*oc, 2*ic+1].copy_(half)
            new_w[2*oc+1, 2*ic].copy_(half)
            new_w[2*oc+1, 2*ic+1].copy_(half)


def expand(old: LegacyNet, seed: int) -> RussianDraughtsNet:
    if (CHANNELS, RESIDUAL_BLOCKS, VALUE_HIDDEN, POLICY_HIDDEN, POLICY_FEATURES) != (64, 6, 64, 64, 360):
        raise RuntimeError("expander expects the 64x6 architecture")
    torch.manual_seed(seed)
    new = RussianDraughtsNet()
    with torch.no_grad():
        # Stem: duplicate every old feature channel.
        for c in range(OLD_CHANNELS):
            new.stem.weight[2*c].copy_(old.stem.weight[c])
            new.stem.weight[2*c+1].copy_(old.stem.weight[c])
            new.stem.bias[2*c] = old.stem.bias[c]
            new.stem.bias[2*c+1] = old.stem.bias[c]

        # Four old residual blocks are widened function-preservingly.
        for bi in range(OLD_BLOCKS):
            ob = old.blocks[bi]; nb = new.blocks[bi]
            duplicate_conv(ob.conv1.weight, nb.conv1.weight)
            duplicate_conv(ob.conv2.weight, nb.conv2.weight)
            for c in range(OLD_CHANNELS):
                nb.conv1.bias[2*c] = ob.conv1.bias[c]
                nb.conv1.bias[2*c+1] = ob.conv1.bias[c]
                nb.conv2.bias[2*c] = ob.conv2.bias[c]
                nb.conv2.bias[2*c+1] = ob.conv2.bias[c]

        # New blocks start as exact identity. Keep conv1 random so conv2 receives
        # useful gradients immediately; zero conv2 makes residual contribution 0.
        for bi in range(OLD_BLOCKS, RESIDUAL_BLOCKS):
            nb = new.blocks[bi]
            nb.conv2.weight.zero_()
            nb.conv2.bias.zero_()

        # Value head: duplicated channels share the old outgoing coefficient.
        new.value_fc1.weight.zero_()
        for h in range(VALUE_HIDDEN):
            for c in range(OLD_CHANNELS):
                half = old.value_fc1.weight[h, c] * 0.5
                new.value_fc1.weight[h, 2*c] = half
                new.value_fc1.weight[h, 2*c+1] = half
        new.value_fc1.bias.copy_(old.value_fc1.bias)
        new.value_fc2.weight.copy_(old.value_fc2.weight)
        new.value_fc2.bias.copy_(old.value_fc2.bias)

        # Policy layout old: 4*32 channel features + 104 fixed features.
        # New: 4*64 channel features + the same 104 fixed features.
        new.policy_fc1.weight.zero_()
        old_group = [0, 32, 64, 96]
        new_group = [0, 64, 128, 192]
        for h in range(POLICY_HIDDEN):
            for og, ng in zip(old_group, new_group):
                for c in range(OLD_CHANNELS):
                    half = old.policy_fc1.weight[h, og + c] * 0.5
                    new.policy_fc1.weight[h, ng + 2*c] = half
                    new.policy_fc1.weight[h, ng + 2*c + 1] = half
            new.policy_fc1.weight[h, 256:360].copy_(old.policy_fc1.weight[h, 128:232])
        new.policy_fc1.bias.copy_(old.policy_fc1.bias)
        new.policy_fc2.weight.copy_(old.policy_fc2.weight)
        new.policy_fc2.bias.copy_(old.policy_fc2.bias)
    return new


def verify_equivalence(old: LegacyNet, new: RussianDraughtsNet, seed: int) -> tuple[float, float]:
    g = torch.Generator().manual_seed(seed ^ 0x5A17)
    states = torch.randn((4, INPUT_PLANES, 8, 8), generator=g)
    owners = torch.tensor([0,0,1,1,2,2,3,3,3], dtype=torch.long)
    from_sq = torch.randint(0, 32, (owners.numel(),), generator=g)
    to_sq = torch.randint(0, 32, (owners.numel(),), generator=g)
    capmask = (torch.rand((owners.numel(), 32), generator=g) > 0.8).float()
    meta = torch.rand((owners.numel(), 8), generator=g)
    old.eval(); new.eval()
    with torch.no_grad():
        ov, op = old(states, owners, from_sq, to_sq, capmask, meta)
        nv, npol = new(states, owners, from_sq, to_sq, capmask, meta)
    return float((ov-nv).abs().max()), float((op-npol).abs().max())


def main():
    print_banner("network expander 32x4 -> 64x6")
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--seed", type=int, default=2026092301)
    ap.add_argument("--model-version", type=int, default=None, help="default: preserve source version")
    args = ap.parse_args()
    old, family, source_version = load_legacy(Path(args.source))
    new = expand(old, args.seed)
    dv, dp = verify_equivalence(old, new, args.seed)
    version = source_version if args.model_version is None else args.model_version
    meta = export_rdnn(new, Path(args.output), version, family)
    print(f"source           : {args.source} family=0x{family:016x} version={source_version}")
    print(f"expanded         : {args.output} architecture=64x6 version={version}")
    print(f"weights          : {meta.weight_count}")
    print(f"equivalence max  : value_logits={dv:.3e} policy_logits={dp:.3e}")
    if dv > 2e-4 or dp > 2e-4:
        raise SystemExit("expanded model is not sufficiently equivalent to source")


if __name__ == "__main__":
    main()
