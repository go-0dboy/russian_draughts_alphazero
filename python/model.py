from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

INPUT_PLANES = 41
CHANNELS = 64
RESIDUAL_BLOCKS = 6
VALUE_HIDDEN = 64
POLICY_HIDDEN = 64
POLICY_FEATURES = 360

PLAYABLE_CELLS = []
for sq in range(32):
    rank = sq // 4
    pos = sq & 3
    file = pos * 2 + (rank & 1)
    PLAYABLE_CELLS.append(rank * 8 + file)
PLAYABLE_CELLS = torch.tensor(PLAYABLE_CELLS, dtype=torch.long)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = CHANNELS):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=True)

    def forward(self, x):
        y = F.relu(self.conv1(x))
        y = self.conv2(y)
        return F.relu(x + y)


class RussianDraughtsNet(nn.Module):
    """Exact-legal-move network. Only the default trunk supports RDNN.

    The policy head never assumes `from -> to` uniquely identifies a Russian
    draughts move. It scores each generated full move from source/destination,
    exact capture mask and cached move metadata.
    """

    def __init__(self, *, blocks=RESIDUAL_BLOCKS, channels=CHANNELS):
        super().__init__()
        if (blocks, channels) not in ((6, 64), (10, 128), (15, 128)):
            raise ValueError("unsupported network size")
        self.channels = channels
        self.policy_features = 4 * channels + 104
        self.register_buffer("cells", PLAYABLE_CELLS.clone(), persistent=False)
        self.stem = nn.Conv2d(INPUT_PLANES, channels, 3, padding=1, bias=True)
        self.blocks = nn.ModuleList([ResidualBlock(channels) for _ in range(blocks)])
        self.value_fc1 = nn.Linear(channels, VALUE_HIDDEN)
        self.value_fc2 = nn.Linear(VALUE_HIDDEN, 3)
        self.policy_fc1 = nn.Linear(self.policy_features, POLICY_HIDDEN)
        self.policy_fc2 = nn.Linear(POLICY_HIDDEN, 1)

    def trunk(self, states):
        x = F.relu(self.stem(states))
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, states, owners, from_sq, to_sq, capmask, meta,
                capture_indices=None, capture_offsets=None):
        feat = self.trunk(states)
        cells = self.cells
        flat = feat.flatten(2)  # [B,C,64]
        playable = flat.index_select(2, cells)  # [B,C,32]
        global_feat = playable.mean(dim=2)
        value_logits = self.value_fc2(F.relu(self.value_fc1(global_feat)))

        if owners.numel() == 0:
            return value_logits, feat.new_empty((0,))

        cap_count = capmask.sum(dim=1, keepdim=True).clamp_min(1.0)
        if capture_indices is None and capture_offsets is None:
            move_playable = playable.index_select(0, owners)  # [M,C,32]
            gather_from = from_sq.view(-1, 1, 1).expand(-1, self.channels, 1)
            gather_to = to_sq.view(-1, 1, 1).expand(-1, self.channels, 1)
            from_feat = move_playable.gather(2, gather_from).squeeze(2)
            to_feat = move_playable.gather(2, gather_to).squeeze(2)
            captured_feat = (move_playable * capmask.unsqueeze(1)).sum(dim=2) / cap_count
        else:
            if capture_indices is None or capture_offsets is None:
                raise ValueError("both capture index tensors are required")
            # Direct gather from [B,32,C]; no per-move board copy.
            squares = playable.transpose(1, 2).contiguous()
            from_feat = squares[owners, from_sq]
            to_feat = squares[owners, to_sq]
            # One bag per move, indices are owner*32+captured square.
            # Empty bags contribute an exact zero vector.
            if capture_indices.numel() == 0:
                captured_feat = feat.new_zeros((owners.numel(), self.channels))
            else:
                captured_feat = F.embedding_bag(
                    capture_indices, squares.reshape(-1, self.channels),
                    capture_offsets, mode="sum", include_last_offset=True,
                ) / cap_count
        move_global = global_feat.index_select(0, owners)
        from_1h = F.one_hot(from_sq, 32).to(feat.dtype)
        to_1h = F.one_hot(to_sq, 32).to(feat.dtype)
        policy_features = torch.cat(
            [move_global, from_feat, to_feat, captured_feat, from_1h, to_1h, capmask, meta],
            dim=1,
        )
        assert policy_features.shape[1] == self.policy_features
        policy_logits = self.policy_fc2(F.relu(self.policy_fc1(policy_features))).squeeze(1)
        return value_logits, policy_logits


def initialize_bootstrap(model: nn.Module, seed: int = 20260922) -> None:
    torch.manual_seed(seed)
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            if module.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(module.bias, -bound, bound)


def from_parameters(state):
    blocks = sum(name.startswith("blocks.") and name.endswith(".conv1.weight") for name in state)
    return RussianDraughtsNet(blocks=blocks, channels=state["stem.weight"].shape[0])


@torch.no_grad()
def grow_network(old, blocks, channels):
    """Preserve old channels exactly and initialize extra features asymmetrically."""
    c = old.channels
    if blocks < len(old.blocks) or channels < c:
        raise ValueError("cannot shrink an existing network")
    if (blocks, channels) == (len(old.blocks), c):
        return old
    new = RussianDraughtsNet(blocks=blocks, channels=channels).to(old.stem.weight)
    new.stem.weight[:c].copy_(old.stem.weight)
    new.stem.bias[:c].copy_(old.stem.bias)
    for src, dst in zip(old.blocks, new.blocks):
        for a, b in ((src.conv1, dst.conv1), (src.conv2, dst.conv2)):
            b.weight[:c, :c].copy_(a.weight)
            b.weight[:c, c:].zero_()
            b.bias[:c].copy_(a.bias)
    for extra in list(new.blocks)[len(old.blocks):]:
        extra.conv2.weight.zero_()
        extra.conv2.bias.zero_()
    new.value_fc1.weight.zero_()
    new.value_fc1.weight[:, :c].copy_(old.value_fc1.weight)
    new.policy_fc1.weight.zero_()
    for i in range(4):
        new.policy_fc1.weight[:, i*channels:i*channels+c].copy_(
            old.policy_fc1.weight[:, i*c:(i+1)*c])
    new.policy_fc1.weight[:, 4*channels:].copy_(old.policy_fc1.weight[:, 4*c:])
    for name in ("policy", "value"):
        getattr(new, name+"_fc1").bias.copy_(getattr(old, name+"_fc1").bias)
        getattr(new, name+"_fc2").load_state_dict(getattr(old, name+"_fc2").state_dict())
    return new.train(old.training)
