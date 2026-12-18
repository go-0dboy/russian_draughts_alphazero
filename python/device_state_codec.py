"""Lossless compact state expansion on the target torch device.

Each of the four bytes of one canonical u32 represents two ranks, which
become 16 FP32 cells via a small, immutable 256 x 16 table.
"""
import numpy as np
import torch

from ipc_state_codec import PLAYABLE


class DeviceStateExpander:
    def __init__(self, device):
        table = np.zeros((256, 16), dtype=np.float32)
        values = np.arange(256, dtype=np.uint32)
        for bit in range(8):
            cell = 8 * (bit // 4) + 2 * (bit % 4) + bit // 4
            table[:, cell] = (values >> bit) & 1
        playable = np.zeros((1, 1, 64), dtype=np.float32)
        playable[:, :, PLAYABLE] = 1.0
        self.table = torch.as_tensor(table, device=device)
        self.playable = torch.as_tensor(playable, device=device)

    def __call__(self, words):
        """[N,40] int32 wire words, reinterpret bytes; never cast scalars."""
        if words.ndim != 2 or words.shape[1] != 40 or words.dtype != torch.int32:
            raise ValueError("invalid compact device words")
        n = words.shape[0]
        if n == 0:
            return self.table.new_empty((0, 41, 8, 8))
        # Last dimension is contiguous; make that explicit even for a
        # strided caller. View, not numeric conversion, preserves byte bits.
        board_bytes = words[:, :32].contiguous().view(torch.uint8).long()
        pieces = self.table[board_bytes].reshape(n, 32, 64)
        scalars = words[:, 32:].contiguous().view(torch.float32)
        layout = torch.cat((pieces, self.playable.expand(n, -1, -1),
                            scalars.unsqueeze(-1).expand(-1, -1, 64)), dim=1)
        return layout.reshape(n, 41, 8, 8)
