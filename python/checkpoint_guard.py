"""Validation of trusted AdamW continuation state."""
import hashlib
import math
from pathlib import Path
import torch


def file_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_model_state(model):
    if any(not p.isfinite().all() for p in model.parameters()):
        raise ValueError("nonfinite checkpoint model")


def restore_adamw(optimizer, saved, *, lr=None, weight_decay=None, resume=False):
    if not isinstance(saved, dict) or not saved.get("state"):
        raise ValueError("checkpoint has no AdamW state")
    optimizer.load_state_dict(saved)
    # Validate hyperparameters and every parameter's optimizer state after
    # PyTorch has mapped serialized IDs onto the current model parameters.
    if len(optimizer.state) != sum(len(g["params"]) for g in optimizer.param_groups):
        raise ValueError("unexpected AdamW parameter states")
    for group in optimizer.param_groups:
        for name in ("lr", "weight_decay", "eps"):
            value = group[name]
            if not math.isfinite(value) or value < 0 or (name == "eps" and value == 0):
                raise ValueError(f"invalid AdamW {name}")
        if len(group["betas"]) != 2 or not all(0 <= b < 1 for b in group["betas"]):
            raise ValueError("invalid AdamW betas")
        if resume and (group["lr"] != lr or group["weight_decay"] != weight_decay):
            raise ValueError("resume requires the original lr and weight decay")
        if lr is not None:
            group["lr"] = lr
        if weight_decay is not None:
            group["weight_decay"] = weight_decay
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not state:
                raise ValueError("checkpoint is missing an AdamW parameter state")
            step = state.get("step")
            if (not isinstance(step, torch.Tensor) or step.numel() != 1
                    or not step.isfinite().all() or step.item() < 1 or step.item() % 1):
                raise ValueError("invalid AdamW step")
            names = ["exp_avg", "exp_avg_sq"]
            if group["amsgrad"]:
                names.append("max_exp_avg_sq")
            for name in names:
                value = state.get(name)
                if (not isinstance(value, torch.Tensor) or value.shape != param.shape
                        or not value.isfinite().all()
                        or (name != "exp_avg" and (value < 0).any())):
                    raise ValueError(f"invalid AdamW {name}")
