"""Experimental architectures; not RDNN exporters or production model formats.

Inherit the exact existing trunk/heads and legal-move scoring. Only width,
depth, and optional channel-gating change. No classical-engine targets.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from model import (RussianDraughtsNet, ResidualBlock, INPUT_PLANES, PLAYABLE_CELLS,
                   VALUE_HIDDEN, POLICY_HIDDEN, initialize_bootstrap, SUPPORTED_LAYOUTS)

SPECS = {
    "4x64": (4, 64, False),
    "6x64": (6, 64, False),
    "6x64-se": (6, 64, True),
    "8x64": (8, 64, False),
    "8x96": (8, 96, False),
    "8x96-se": (8, 96, True),
    "10x96": (10, 96, False),
    "10x128": (10, 128, False),
    "15x128": (15, 128, False),
}
DEFAULT_MODELS = ("6x64", "4x64", "6x64-se", "8x64", "8x96", "8x96-se")
PRODUCTION = set(SUPPORTED_LAYOUTS)


class SEBlock(ResidualBlock):
    """Residual channel attention with an initially identity gate.

    Squeeze averages the 32 playable cells, as do the existing heads.
    Excitation uses C/8 hidden units and 2*sigmoid for an identity gate
    when the final excitation layer is zero.
    """
    def __init__(self, channels):
        super().__init__(channels)
        self.register_buffer("se_cells", PLAYABLE_CELLS.clone(), persistent=False)
        self.se_reduce = nn.Linear(channels, max(1, channels//8))
        self.se_expand = nn.Linear(max(1, channels//8), channels)

    def forward(self, x):
        y = self.conv2(F.relu(self.conv1(x)))
        squeeze = y.flatten(2).index_select(2, self.se_cells).mean(dim=2)
        gate = 2.0 * torch.sigmoid(self.se_expand(F.relu(self.se_reduce(squeeze))))
        return F.relu(x + y * gate[:, :, None, None])


class ResearchNet(RussianDraughtsNet):
    """Same forward and policy/value heads, separate from RDNN ABI."""
    def __init__(self, blocks, channels, se):
        nn.Module.__init__(self)
        self.channels = channels
        self.policy_features = 4*channels+104
        self.register_buffer("cells", PLAYABLE_CELLS.clone(), persistent=False)
        self.stem = nn.Conv2d(INPUT_PLANES, channels, 3, padding=1, bias=True)
        block = SEBlock if se else ResidualBlock
        self.blocks = nn.ModuleList([block(channels) for _ in range(blocks)])
        self.value_fc1 = nn.Linear(channels, VALUE_HIDDEN)
        self.value_fc2 = nn.Linear(VALUE_HIDDEN, 3)
        self.policy_fc1 = nn.Linear(self.policy_features, POLICY_HIDDEN)
        self.policy_fc2 = nn.Linear(POLICY_HIDDEN, 1)


def fresh(name, seed):
    blocks, channels, se = SPECS[name]
    torch.manual_seed(seed)
    base = (RussianDraughtsNet(blocks=blocks, channels=channels) if (blocks,channels) in PRODUCTION
            else ResearchNet(blocks,channels,False))
    initialize_bootstrap(base,seed)
    if not se:
        return base
    # Match the entire base network, not only the random seed. The new
    # SE reduce layers remain random, and the zero expansion makes the
    # new candidate initially function-identical to the plain model.
    model = ResearchNet(blocks,channels,True)
    result = model.load_state_dict(base.state_dict(),strict=False)
    if result.unexpected_keys or len(result.missing_keys) != 4*blocks or not all(".se_" in k for k in result.missing_keys):
        raise RuntimeError(f"unexpected SE state difference: {result}")
    with torch.no_grad():
        for block in model.blocks:
            block.se_expand.weight.zero_()
            block.se_expand.bias.zero_()
    return model
