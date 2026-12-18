"""CPU shape, exact warm-start and trainability checks for experiment models."""
import torch
from research_model import DEFAULT_MODELS, SPECS, fresh
from model import RussianDraughtsNet, initialize_bootstrap
from train import policy_loss

torch.set_num_threads(1)
torch.manual_seed(7)
states = torch.rand(3,41,8,8)
owners = torch.tensor([0,0,1,1,1,2])
fr = torch.tensor([0,1,2,3,4,5])
to = torch.tensor([12,13,14,15,16,17])
cap = torch.zeros(6,32); cap[2,9] = 1
meta = torch.rand(6,8)
inputs = (states, owners, fr, to, cap, meta)
visits = torch.tensor([10.,20.,10.,20.,40.,1.])
valid = torch.ones(3,dtype=torch.bool)
seed = 42

base = RussianDraughtsNet()
initialize_bootstrap(base,seed)
control = fresh("6x64",seed)
assert all(torch.equal(v,control.state_dict()[k]) for k,v in base.state_dict().items())
expected_parameters = {"4x64":346628,"6x64":494340,"6x64-se":500916,
                       "8x64":642052,"8x96":1401924,"8x96-se":1421220}
for name in DEFAULT_MODELS:
    model = fresh(name,seed)
    b,c,se = SPECS[name]
    assert len(model.blocks) == b and model.channels == c
    assert sum(q.numel() for q in model.parameters()) == expected_parameters[name]
    w,p = model(*inputs)
    assert w.shape == (3,3) and p.shape == (6,)
    assert torch.isfinite(w).all() and torch.isfinite(p).all()
    if se:
        plain = fresh(name.removesuffix("-se"),seed)
        w0,p0 = plain(*inputs)
        assert torch.equal(w,w0) and torch.equal(p,p0), name
        assert sum(q.numel() for q in model.parameters()) > sum(q.numel() for q in plain.parameters())
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)
    loss = torch.nn.functional.cross_entropy(w,torch.tensor([0,1,2])) + policy_loss(p,visits,owners,valid)
    loss.backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
    if se:
        assert any(block.se_expand.weight.grad.abs().sum().item() > 0 for block in model.blocks), name
    optimizer.step()
    assert all(torch.isfinite(q).all() for q in model.parameters())
    empty = (states, owners[:0], fr[:0], to[:0], cap[:0], meta[:0])
    w1,p1 = model(*empty)
    assert w1.shape == (3,3) and p1.shape == (0,)
print("research architectures: shapes, base/SE identity, gradients, empty policy OK")
