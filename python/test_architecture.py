from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from architecture_bench import SIZES
from model import RussianDraughtsNet
from model_io import export_rdnn, load_rdnn
from torch_dataset import decode_move


@torch.no_grad()
def test_architecture():
    # c3 -> e1, same king, three victims, no enemy kings. Only one bit
    # in the symmetric difference is connected to the policy output.
    moves = []
    for third in (14, 19):
        bits = (1 << 6) | (1 << 13) | (1 << third)
        packed = bits | (9 << 37) | (2 << 32) | (7 << 43) | (3 << 46)
        moves.append(decode_move(packed, 0))
    fr, to, mask, meta = [torch.stack([torch.as_tensor(v) for v in column])
                          for column in zip(*moves)]
    assert torch.equal(meta[0], meta[1]) and (mask[0] != mask[1]).sum() == 2
    for blocks, channels in SIZES:
        net = RussianDraughtsNet(blocks=blocks, channels=channels)
        for p in net.parameters():
            p.zero_()
        net.policy_fc1.weight[0, 4*channels + 64 + 14] = 1
        net.policy_fc2.weight[0, 0] = 1
        wdl, logits = net(torch.zeros(1, 41, 8, 8), torch.zeros(2, dtype=torch.long),
                          fr, to, mask, meta)
        assert logits.tolist() == [1, 0] and wdl.shape == (1, 3)
        if channels != 64:
            with TemporaryDirectory() as folder:
                path = Path(folder)/"test.rdnn"
                for op in (lambda: export_rdnn(net, path, 1), lambda: load_rdnn(net, path)):
                    try:
                        op()
                    except ValueError as exc:
                        assert "6x64" in str(exc)
                    else:
                        raise AssertionError("invalid RDNN size accepted")
                assert not path.exists()
    print("capture masks and architecture guards OK")
