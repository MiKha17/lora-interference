import random
from pathlib import Path

import torch
from torch.nn import functional as F
from common import (
    NLI,
    batches,
    cal_order,
    category,
    load,
    model_eval,
    save,
    specs,
    split,
    stable_seed,
)
from geometry import context, added, jvp_batch, ce_geometry
from measure import coeff_vector


def select_pairs(config, idx, n):
    adapters = specs(config)
    task = adapters[idx][1]
    rng = random.Random(stable_seed(config["data_seed"], "diagnostic", idx))
    groups = {}
    for j, (_, other_task, _) in enumerate(adapters):
        if j != idx:
            groups.setdefault(category(task, other_task), []).append(j)
    keys = sorted(groups)
    rng.shuffle(keys)
    out = []
    while len(out) < n:
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop(rng.randrange(len(groups[k]))))
        if not any(groups.values()):
            break
    return out


def run(root, config, device, idx):
    root = Path(root)
    name, task, _ = specs(config)[idx]
    out = root / "diagnostics" / f"{name}.pt"
    if out.exists():
        return
    model, keys, _, recv, stacks = context(root, config, device, idx)
    ggn = load(root / "ggn" / f"{name}.pt")
    exact = load(root / "exact" / f"{name}.pt")
    indices = exact["indices"]
    data = split(root, task, "calibration")
    n = len(indices)
    count = len(stacks[0])
    partial = out.with_suffix(".partial.pt")
    state = (
        load(partial)
        if partial.exists()
        else {"residual": [], "distribution": [], "done_residual": [], "done_distribution": []}
    )
    for j in select_pairs(config, idx, config["diagnostic_pairs_per_receiver"]):
        if j in state["done_residual"]:
            continue
        z = ggn["z"][indices]
        d = ggn["d"][indices, j]
        y = ggn["y"][indices]
        base_loss = F.cross_entropy(z, y, reduction="none")
        a = float(ggn["a"][indices, j].mean())
        q = float(ggn["K"][indices, j, j].mean())
        qh = float(exact["H"][-1, j, j])
        for lam in (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0):
            w = added(recv, stacks, coeff_vector(count, [j], lam, device))
            l, _, _ = model_eval(
                model, dict(zip(keys, w)), data, config["eval_batch"], device, indices
            )
            actual = float((l - base_loss).double().mean())
            linear = float(
                (F.cross_entropy(z + lam * d, y, reduction="none") - base_loss).double().mean()
            )
            pred_ggn = lam * a + 0.5 * lam * lam * q
            pred_exact = lam * a + 0.5 * lam * lam * qh
            state["residual"].append(
                {
                    "incoming": j,
                    "lambda": lam,
                    "n": n,
                    "measured": actual,
                    "linearized": linear,
                    "ggn": pred_ggn,
                    "exact": pred_exact,
                    "residual_g": actual - pred_ggn,
                    "residual_h": actual - pred_exact,
                    "network_error": actual - linear,
                    "loss_quadratic_error": linear - pred_ggn,
                }
            )
        state["done_residual"].append(j)
        save(partial, state)
    if task in NLI:
        other = [u for u in NLI if u != task]
        related = [u for u in other if u in NLI[:5] and task in NLI[:5]]
        unrelated = [u for u in other if not (u in NLI[:5] and task in NLI[:5])]
        rng = random.Random(stable_seed(config["data_seed"], "dist", idx))
        sources = (
            [task]
            + ([rng.choice(related)] if related else [])
            + ([rng.choice(unrelated)] if unrelated else [])
        )
        for j in select_pairs(config, idx, config["distribution_pairs_per_receiver"]):
            if j in state["done_distribution"]:
                continue
            vals = {}
            pair_sources = list(
                dict.fromkeys(
                    sources + ([specs(config)[j][1]] if specs(config)[j][1] in NLI else [])
                )
            )
            for src in pair_sources:
                source_data = split(root, src, "calibration")
                source_indices = cal_order(config, src, len(source_data["labels"]))[:n]
                slopes = []
                curvatures = []
                for x, y in batches(source_data, config["geometry_batch"], device, source_indices):
                    z, d = jvp_batch(model, keys, recv, tuple(s[j : j + 1] for s in stacks), x)
                    a, K = ce_geometry(z, d, y)
                    slopes.append(a[:, 0].cpu())
                    curvatures.append(K[:, 0, 0].cpu())
                vals[src] = (torch.cat(slopes), torch.cat(curvatures))
            vals["mixed"] = tuple(
                torch.cat(
                    [
                        v[k][: n // len(pair_sources) + (i < n % len(pair_sources))]
                        for i, v in enumerate(vals.values())
                    ]
                )
                for k in range(2)
            )
            for src, (a, q) in vals.items():
                for lam in config["lambdas"]:
                    state["distribution"].append(
                        {
                            "incoming": j,
                            "source": src,
                            "is_incoming": src == specs(config)[j][1],
                            "lambda": lam,
                            "n": len(a),
                            "A": float(a.mean()),
                            "Q_G": float(q.mean()),
                            "prediction": float(lam * a.mean() + 0.5 * lam**2 * q.mean()),
                        }
                    )
            state["done_distribution"].append(j)
            save(partial, state)
    save(out, state)
    partial.unlink(missing_ok=True)
