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
    print("capture masks OK")


@torch.no_grad()
def test_growth():
    import os
    import subprocess
    from model import grow_network
    from model_io import network_for_file
    repo = Path(__file__).resolve().parents[1]
    smoke = repo/"target/release/examples/nn_python_smoke"
    torch.manual_seed(33)
    net = RussianDraughtsNet()
    load_rdnn(net, repo/"models/bootstrap_a2_v1.rdnn")
    args = (torch.randn(3, 41, 8, 8), torch.arange(3).repeat_interleave(4),
            torch.arange(12), torch.arange(12)+10, torch.randint(0, 2, (12, 32)).float(),
            torch.rand(12, 8))
    with TemporaryDirectory() as folder:
        for i, (blocks, channels) in enumerate(SIZES[1:], 2):
            expected = net(*args)
            net = grow_network(net, blocks, channels)
            for x, y in zip(expected, net(*args)):
                torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-5)
                print("growth max abs", blocks, float((x-y).abs().max()))
            # Exercise the last convolution even for an odd number of blocks.
            net.blocks[-1].conv2.weight.normal_(0, 0.001)
            path = Path(folder)/f"{blocks}.rdnn"
            export_rdnn(net, path, i)
            restored = network_for_file(path)
            load_rdnn(restored, path)
            assert all(torch.equal(a,b) for a,b in zip(net.parameters(), restored.parameters()))
            if smoke.is_file():
                subprocess.run([smoke, path], cwd=repo, check=True, timeout=180,
                               env=dict(os.environ, AZ_TORCH_DEVICE="cpu"))
            bad = bytearray(path.read_bytes())
            bad[18] = 11
            path.write_bytes(bad)
            try:
                network_for_file(path)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid shape accepted")
