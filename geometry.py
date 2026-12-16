from pathlib import Path

import torch
from torch.func import functional_call, jvp, grad
from torch.nn import functional as F
from common import batches, cal_order, load, save, specs, split
from train import build, modules
from lora import weight_delta


def context(root, config, device, idx):
    _, task, _ = specs(config)[idx]
    model = build(config, device, task, root)
    keys = tuple(k + ".weight" for k in modules(model))
    base = tuple(model.get_parameter(k).detach() for k in keys)
    factors = [load(Path(root) / "adapters" / f"{a}.pt")["factors"] for a, _, _ in specs(config)]
    stacks = []
    for key in keys:
        layer = key.removesuffix(".weight")
        updates = [
            weight_delta(
                f[layer]["A"].to(device), f[layer]["B"].to(device), config["rank"], config["alpha"]
            )
            for f in factors
        ]
        stacks.append(torch.stack(updates))
    stacks = tuple(stacks)
    recv = tuple(w + d[idx] for w, d in zip(base, stacks))
    return model, keys, base, recv, stacks


def logits(model, keys, weights, x):
    return functional_call(model, dict(zip(keys, weights)), (), x).logits


def direction(stacks, j):
    return tuple(d[j] for d in stacks)


def project(stacks, vec):
    return sum(d.flatten(1) @ v.flatten() for d, v in zip(stacks, vec))


def added(weights, stacks, coeff):
    return tuple(w + (coeff @ d.flatten(1)).reshape_as(w) for w, d in zip(weights, stacks))


def gram(stacks):
    return sum(d.flatten(1) @ d.flatten(1).T for d in stacks)


def ce_geometry(z, d, y):
    p = z.softmax(-1)
    residual = p - F.one_hot(y, z.shape[-1]).to(p)
    a = torch.einsum("bc,bjc->bj", residual, d)
    centered = d - (d * p[:, None, :]).sum(-1, keepdim=True)
    v = centered * p.sqrt()[:, None, :]
    K = v @ v.transpose(1, 2)
    return a, K


def fisher_batch(model, keys, weights, stacks, idx, x, y):
    inputs = {}
    outputs = {}
    hooks = []

    def hook(k):
        def f(m, args, out):
            inputs[k] = args[0].detach()
            outputs[k] = out

        return f

    for k in keys:
        hooks.append(model.get_submodule(k.removesuffix(".weight")).register_forward_hook(hook(k)))
    try:
        w = tuple(v.detach().requires_grad_() for v in weights)
        z = logits(model, keys, w, x)
        grads = torch.autograd.grad(
            F.cross_entropy(z, y, reduction="sum"), tuple(outputs[k] for k in keys)
        )
        dot = z.new_zeros(len(y), len(stacks[0]))
        norm = torch.zeros_like(dot)
        slopes = torch.zeros_like(dot)
        for k, g, d in zip(keys, grads, stacks):
            flat = d.flatten(1)
            per = torch.bmm(g.transpose(1, 2), inputs[k]).flatten(1)
            slopes += per @ flat.T
            sq = per.square()
            dot += sq @ (flat * flat[idx]).T
            norm += sq @ flat.square().T
        return dot.detach(), norm.detach(), slopes.detach()
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def jvp_batch(model, keys, weights, stacks, x):
    fn = lambda *w: logits(model, keys, w, x)
    d = []
    z = None
    for j in range(len(stacks[0])):
        z, dj = jvp(fn, weights, direction(stacks, j))
        d.append(dj)
    return z, torch.stack(d, dim=1)


def finite(*xs):
    if not all(torch.isfinite(x).all() for x in xs):
        raise RuntimeError("Nonfinite derivative")


def geometry_data(
    model, keys, base, recv, stacks, idx, data, config, device, indices, partial=None
):
    fields = ("z", "d", "y", "a", "K", "functional", "fisher_dot", "fisher_norm", "reverse_a")
    state = load(partial) if partial and partial.exists() else {k: [] for k in fields}
    done = sum(len(x) for x in state["y"])
    for x, y in batches(data, config["geometry_batch"], device, indices[done:]):
        z, d = jvp_batch(model, keys, recv, stacks, x)
        _, d0 = jvp_batch(model, keys, base, stacks, x)
        a, K = ce_geometry(z, d, y)
        functional_cosine = F.cosine_similarity(d0, d0[:, idx : idx + 1], dim=-1, eps=1e-12)
        fisher_dot, fisher_norm, reverse_slope = fisher_batch(model, keys, recv, stacks, idx, x, y)
        finite(z, d, a, K, functional_cosine, fisher_dot, fisher_norm, reverse_slope)
        if not torch.allclose(a, reverse_slope, atol=3e-4, rtol=5e-3):
            raise RuntimeError(
                f"JVP / reverse slope mismatch {(a-reverse_slope).abs().max().item()}"
            )
        for k, v in zip(
            fields, (z, d, y, a, K, functional_cosine, fisher_dot, fisher_norm, reverse_slope)
        ):
            state[k].append(v.detach().cpu())
        if partial:
            save(partial, state)
    return {k: torch.cat(v) for k, v in state.items()}


def run_ggn(root, config, device, idx):
    root = Path(root)
    name, task, _ = specs(config)[idx]
    out = root / "ggn" / f"{name}.pt"
    if out.exists():
        return
    model, keys, base, recv, stacks = context(root, config, device, idx)
    data = split(root, task, "calibration")
    rows = geometry_data(
        model,
        keys,
        base,
        recv,
        stacks,
        idx,
        data,
        config,
        device,
        torch.arange(len(data["labels"])),
        out.with_suffix(".partial.pt"),
    )
    rows["parameter_gram"] = gram(stacks).cpu()
    save(out, rows)
    out.with_suffix(".partial.pt").unlink(missing_ok=True)


def hvp_batch(model, keys, recv, stacks, x, y, j):
    def loss(w):
        return F.cross_entropy(logits(model, keys, w, x), y, reduction="sum")

    g, h = jvp(grad(loss), (recv,), (direction(stacks, j),))
    return project(stacks, g).detach(), project(stacks, h).detach()


def reverse_scalar(model, keys, recv, stacks, x, y, j):
    with torch.enable_grad():
        t = recv[0].new_zeros(()).requires_grad_()
        w = tuple(a + t * d[j] for a, d in zip(recv, stacks))
        loss = F.cross_entropy(logits(model, keys, w, x), y, reduction="sum")
        g = torch.autograd.grad(loss, t, create_graph=True)[0]
        h = torch.autograd.grad(g, t)[0]
    return g.detach(), h.detach()


def run_exact(root, config, device, idx):
    root = Path(root)
    name, task, _ = specs(config)[idx]
    out = root / "exact" / f"{name}.pt"
    if out.exists():
        return
    model, keys, _, recv, stacks = context(root, config, device, idx)
    data = split(root, task, "calibration")
    n = min(config["exact_n"], len(data["labels"]))
    order = cal_order(config, task, len(data["labels"]))[:n]
    sizes = sorted({v for v in config["exact_sizes"] if v <= n} | {n})
    count = len(stacks[0])
    partial = out.with_suffix(".partial.pt")
    state = load(partial) if partial.exists() else {"columns": {}, "slopes": {}}
    for j in range(count):
        if j == idx or str(j) in state["columns"]:
            continue
        total_h = torch.zeros(count, device=device)
        total_a = torch.zeros_like(total_h)
        columns = []
        slopes = []
        start = 0
        for end in sizes:
            for batch_idx, (x, y) in enumerate(
                batches(data, config["hvp_batch"], device, order[start:end])
            ):
                a, h = hvp_batch(model, keys, recv, stacks, x, y, j)
                finite(a, h)
                if start == 0 and batch_idx == 0:
                    reverse_a, reverse_h = reverse_scalar(model, keys, recv, stacks, x, y, j)
                    if not torch.allclose(
                        torch.stack((a[j], h[j])),
                        torch.stack((reverse_a, reverse_h)),
                        atol=3e-4,
                        rtol=5e-3,
                    ):
                        raise RuntimeError(f"Exact HVP check failed: {name} direction {j}")
                total_a += a
                total_h += h
            columns.append((total_h / end).cpu())
            slopes.append((total_a / end).cpu())
            start = end
        state["columns"][str(j)] = torch.stack(columns)
        state["slopes"][str(j)] = torch.stack(slopes)
        save(partial, state)
    H = torch.zeros(len(sizes), count, count)
    A = torch.zeros_like(H)
    for j in range(count):
        if j != idx:
            H[:, :, j] = state["columns"][str(j)]
            A[:, :, j] = state["slopes"][str(j)]
    incoming = [j for j in range(count) if j != idx]
    raw = H[:, incoming][:, :, incoming]
    asym = (raw - raw.transpose(1, 2)).abs()
    scale = raw.abs().amax().clamp_min(1e-8)
    error = float(asym.max() / scale)
    if error > 0.02:
        raise RuntimeError(f"Exact HVP symmetry error {error:.4g}")
    H = (H + H.transpose(1, 2)) / 2
    H[:, idx, :] = 0
    H[:, :, idx] = 0
    save(
        out,
        {
            "H": H,
            "A": A[:, :, incoming].mean(-1),
            "sizes": sizes,
            "indices": order,
            "relative_asymmetry": error,
        },
    )
    partial.unlink(missing_ok=True)
