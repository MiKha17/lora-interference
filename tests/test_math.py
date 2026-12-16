import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import hessian
from geometry import ce_geometry, hvp_batch, reverse_scalar, jvp_batch, fisher_batch, gram, added
from measure import choose_sets, scale_for
from common import specs, category


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.out = nn.Linear(4, 3)

    def forward(self, input_ids, attention_mask=None):
        x = self.proj(input_ids).tanh().mean(1)
        return SimpleNamespace(logits=self.out(x))


def test_geometry():
    torch.manual_seed(12)
    model = Tiny().double().eval().requires_grad_(False)
    keys = ("proj.weight",)
    w = (model.proj.weight.detach(),)
    D = (torch.randn(5, 4, 4, dtype=torch.double) * 0.1,)
    x = {"input_ids": torch.randn(7, 3, 4, dtype=torch.double)}
    y = torch.tensor([0, 1, 2, 1, 0, 1, 2])
    z, d = jvp_batch(model, keys, w, D, x)
    a, G = ce_geometry(z, d, y)

    def loss(c):
        from geometry import logits

        return F.cross_entropy(logits(model, keys, added(w, D, c), x), y, reduction="sum")

    zero = torch.zeros(5, dtype=torch.double)
    exact = hessian(loss)(zero)
    grad = torch.func.grad(loss)(zero)
    H = torch.stack([hvp_batch(model, keys, w, D, x, y, j)[1] for j in range(5)], dim=1)
    torch.testing.assert_close(H, exact)
    torch.testing.assert_close(a.sum(0), grad)
    assert (torch.linalg.eigvalsh(G.sum(0)) >= -1e-10).all()
    _, _, rev = fisher_batch(model, keys, w, D, 0, x, y)
    torch.testing.assert_close(rev, a)
    for j in range(5):
        aa, hh = reverse_scalar(model, keys, w, D, x, y, j)
        torch.testing.assert_close(aa, grad[j])
        torch.testing.assert_close(hh, H[j, j])
    ids = [1, 2, 4]
    beta = 0.25
    sub = H[ids][:, ids]
    joint = beta * grad[ids].sum() + 0.5 * beta**2 * sub.sum()
    add = beta * grad[ids].sum() + 0.5 * beta**2 * sub.diag().sum()
    torch.testing.assert_close(joint - add, beta**2 * sub.triu(1).sum())


def test_design():
    c = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
    s = specs(c)
    assert len(s) == 24
    from collections import Counter

    counts = Counter(
        category(t, u) for i, (_, t, _) in enumerate(s) for j, (_, u, _) in enumerate(s) if i != j
    )
    assert counts == {
        "same_domain": 24,
        "cross_genre": 80,
        "cross_nli_dataset": 88,
        "cross_nli_binary": 280,
        "cross_binary": 80,
    }
    for i in range(24):
        groups = choose_sets(c, i)
        assert len(groups) == 101
        assert len({tuple(g["ids"]) for g in groups}) == 101
        assert all(i not in g["ids"] for g in groups)
    d = (torch.randn(24, 3, 4),)
    G = gram(d)
    ids = [1, 3, 7]
    s = scale_for("norm", ids, G)
    torch.testing.assert_close(G[ids][:, ids].sum().sqrt() * s, G[ids][:, ids].diag().mean().sqrt())


def test_split():
    import random
    from prepare import allocate

    rows = [([f"text{j//3}", f"other{j}"], j % 3, str(j // 3), str(j), str(j)) for j in range(90)]
    held = rows[:3]
    blocked = {"0"}
    s = allocate(
        rows,
        held,
        {"validation": 4, "calibration": 4, "head": 8, "train": 50},
        random.Random(1),
        blocked,
    )
    sets = [{r[2] for r in rs} for rs in s.values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1 :])
    assert len(s["train"]) == 50


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_geometry()
    test_design()
    test_split()
    print(
        "PASS: dense Hessian vs aggregate HVP, GGN, reverse slopes, Fisher, cross terms, sampling, split disjointness"
    )
