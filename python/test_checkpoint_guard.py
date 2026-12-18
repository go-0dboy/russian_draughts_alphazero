import copy
import torch
from checkpoint_guard import restore_adamw


def test_checkpoint_guard():
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()
    saved = optimizer.state_dict()
    fresh = torch.optim.AdamW(model.parameters())
    restore_adamw(fresh, copy.deepcopy(saved), lr=.002, weight_decay=.003)
    assert fresh.param_groups[0]["lr"] == .002
    assert fresh.param_groups[0]["weight_decay"] == .003
    for field, corrupt in [
        ("exp_avg", lambda x: torch.full_like(x, torch.nan)),
        ("exp_avg_sq", lambda x: torch.full_like(x, -1.)),
        ("exp_avg", lambda x: torch.zeros(99)),
        ("step", lambda x: torch.tensor(float("inf"))),
    ]:
        broken = copy.deepcopy(saved)
        first = next(iter(broken["state"].values()))
        first[field] = corrupt(first[field])
        try:
            restore_adamw(fresh, broken)
            raise AssertionError(f"invalid {field} accepted")
        except ValueError:
            pass
    try:
        restore_adamw(fresh, saved, lr=.002, weight_decay=.01, resume=True)
        raise AssertionError("resume changed LR")
    except ValueError:
        pass
    print("AdamW state and explicit LR OK")


if __name__ == "__main__":
    test_checkpoint_guard()
