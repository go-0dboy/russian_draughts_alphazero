"""Compare complete policy/value outputs AND parameter gradients."""
import argparse
import numpy as np
import torch

from model import RussianDraughtsNet
from policy_capture_index import capture_index


def case(model, device, rng, masks):
    m = len(masks)
    # Position 1 has no moves; indices include repeated owners/squares.
    owners = np.resize(np.array([0, 0, 2, 2, 2, 3, 4], np.int64), m)
    fr = rng.integers(0, 32, m, dtype=np.int64)
    to = rng.integers(0, 32, m, dtype=np.int64)
    features = rng.normal(size=(m, 8)).astype(np.float32)
    states = rng.normal(size=(5, 41, 8, 8)).astype(np.float32)
    indices, offsets = capture_index(owners, masks)
    for i, owner in enumerate(owners):
        np.testing.assert_array_equal(indices[offsets[i]:offsets[i+1]],
                                      owner*32 + np.flatnonzero(masks[i]))
    inputs = tuple(torch.as_tensor(x, device=device) for x in
                   (states, owners, fr, to, masks, features))
    extra = tuple(torch.as_tensor(x, device=device) for x in (indices, offsets))

    def run(indexed):
        model.zero_grad(set_to_none=True)
        value, policy = model(*inputs, *extra) if indexed else model(*inputs)
        loss = value.square().mean() + (policy.square().mean() if m else 0)
        loss.backward()
        grads = {k: v.grad.detach().clone() for k, v in model.named_parameters()
                 if v.grad is not None}
        return value.detach(), policy.detach(), grads

    refv, refp, refg = run(False)
    gotv, gotp, gotg = run(True)
    torch.testing.assert_close(gotv, refv, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(gotp, refp, rtol=2e-5, atol=2e-6)
    assert refg.keys() == gotg.keys()
    for name in refg:
        torch.testing.assert_close(gotg[name], refg[name], rtol=3e-4, atol=3e-6,
                                   msg=f"gradient mismatch: {name}")
    return float((gotp-refp).abs().max()) if m else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng = np.random.default_rng(4321)
    masks = np.zeros((31, 32), np.float32)
    for i in range(len(masks)):
        if i % 3:
            masks[i, rng.choice(32, size=i % 12 + 1, replace=False)] = 1
    max_diff = 0.0
    # The larger trunk shares the same feature assembly implementation.
    for blocks, channels in ((6, 64), (10, 128)):
        model = RussianDraughtsNet(blocks=blocks, channels=channels).to(args.device)
        for mask in (masks, np.zeros_like(masks), masks[:0]):
            max_diff = max(max_diff, case(model, args.device, rng, mask))
    print(f"Indexed policy logits + gradients ({args.device}): OK, max logit diff={max_diff:.3g}")


if __name__ == "__main__":
    main()
