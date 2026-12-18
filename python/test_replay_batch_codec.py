"""Exact scalar/vector replay state and collate parity, including history, colors and draws."""
import random
import numpy as np
import torch

from dataset_format import RawSample
from torch_dataset import (encode_state, encode_states_vector, collate_training,
                           collate_training_vector)
from train import policy_loss, value_classes
from model import RussianDraughtsNet

torch.set_num_threads(1)
rng = random.Random(20261230)


def sample(i):
    side = i % 2
    length = i % 9
    history = []
    for h in range(8):
        white = rng.getrandbits(32)
        black = rng.getrandbits(32) & ~white
        kings = rng.getrandbits(32) & (white | black)
        history.append(white | (black << 32) | (kings << 64) | ((side ^ (h % 2)) << 96))
    return RawSample(tuple(history), length, i % 6, i % 200, i % 100,
                     i % 50, i % 22, i % 12, i % 3, (i+1) % 3,
                     0, 0, i % 7, 0, 0, 0.0, i % 3 - 1)


def item(s, i):
    moves = [(j, (j+1) % 32, np.zeros(32, np.float32), np.zeros(8, np.float32))
             for j in range(i % 7)]
    return dict(state=s, value=s.value, policy_valid=bool(moves),
                has_draw_claim=i % 2 == 0, claim_visits=i % 3,
                moves=moves, visits=torch.arange(1, len(moves)+1, dtype=torch.float32))


samples = [sample(i) for i in range(257)]
expected = torch.stack([encode_state(s) for s in samples])
for batch_size in (1, 7, 32, 256, 257):
    actual = torch.cat([encode_states_vector(samples[i:i+batch_size])
                        for i in range(0, len(samples), batch_size)])
    assert torch.equal(actual, expected), batch_size
assert encode_states_vector([]).shape == (0, 41, 8, 8)

raw = [item(s, i) for i, s in enumerate(samples[:12])]
a = collate_training([dict(x, state=encode_state(x["state"])) for x in raw])
b = collate_training_vector(raw)
for k in a:
    if isinstance(a[k], torch.Tensor):
        assert torch.equal(a[k], b[k]), k
    else:
        assert a[k] == b[k], k

torch.manual_seed(42)
model = RussianDraughtsNet()
def run(batch):
    model.zero_grad(set_to_none=True)
    wdl, logits = model(*(batch[k] for k in ("states", "owners", "from_sq", "to_sq", "capmask", "meta")))
    loss = torch.nn.functional.cross_entropy(wdl, value_classes(batch["values"]))
    loss += policy_loss(logits, batch["visits"], batch["owners"], batch["policy_valid"])
    loss.backward()
    return loss.detach().clone(), [p.grad.detach().clone() for p in model.parameters()]
loss_a, grads_a = run(a)
loss_b, grads_b = run(b)
assert torch.equal(loss_a, loss_b)
assert all(torch.equal(x, y) for x, y in zip(grads_a, grads_b))
print("Replay batch codec: exact state, collate, loss and gradient parity OK")
