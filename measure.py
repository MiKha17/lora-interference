import itertools
import math
import random
from pathlib import Path

import torch
from common import category, common_eval, head, load, model_eval, save, specs, split, stable_seed
from geometry import context, added, gram


def coeff_vector(count, ids, value, device):
    coeff = torch.zeros(count, device=device)
    coeff[list(ids)] = value
    return coeff


def choose_sets(config, idx):
    adapters = specs(config)
    count = len(adapters)
    task = adapters[idx][1]
    pool = [j for j in range(count) if j != idx]
    rng = random.Random(stable_seed(config["data_seed"], "multi", idx))
    result = []
    for size in config["multi_sizes"]:
        if size > len(pool):
            continue
        target = min(config["multi_per_size"], math.comb(len(pool), size))
        selected = set()
        compatible = [j for j in pool if head(adapters[j][1]) == head(task)]
        other = [j for j in pool if j not in compatible]
        feasible = list(range(max(0, size - len(other)), min(size, len(compatible)) + 1))
        rng.shuffle(feasible)
        counts = dict.fromkeys(feasible, 0)
        caps = {
            k: math.comb(len(compatible), k) * math.comb(len(other), size - k) for k in feasible
        }
        while len(selected) < target:
            for k in feasible:
                if len(selected) >= target:
                    break
                if counts[k] >= caps[k]:
                    continue
                for _ in range(200):
                    group = tuple(sorted(rng.sample(compatible, k) + rng.sample(other, size - k)))
                    if group not in selected:
                        break
                else:
                    group = next(
                        tuple(sorted(a + b))
                        for a in itertools.combinations(compatible, k)
                        for b in itertools.combinations(other, size - k)
                        if tuple(sorted(a + b)) not in selected
                    )
                selected.add(group)
                counts[k] += 1
        groups = sorted(selected)
        rng.shuffle(groups)
        for k, group in enumerate(groups):
            result.append(
                {
                    "ids": list(group),
                    "m": size,
                    "controls": k < config["control_per_size"],
                    "same_head": sum(head(adapters[j][1]) == head(task) for j in group),
                    "distinct_domains": len({adapters[j][1] for j in group}),
                    "categories": sorted({category(task, adapters[j][1]) for j in group}),
                }
            )
    return result


def scale_for(protocol, ids, G):
    if protocol == "add":
        return 1.0
    if protocol == "average":
        return 1.0 / len(ids)
    if protocol == "norm":
        sub = G[ids][:, ids]
        denom = float(sub.sum().clamp_min(0).sqrt())
        target = float(sub.diag().mean().clamp_min(0).sqrt())
        return target / max(denom, 1e-12)
    raise ValueError(protocol)


def measure_pair(root, config, device, idx):
    root = Path(root)
    name, task, _ = specs(config)[idx]
    out = root / "pair" / f"{name}.pt"
    if out.exists():
        return
    model, keys, base, recv, stacks = context(root, config, device, idx)
    data = split(root, task, "heldout")
    count = len(stacks[0])
    batch_size = config["eval_batch"]
    partial = out.with_suffix(".partial.pt")
    state = load(partial) if partial.exists() else {}
    if not state:
        state["reference"] = model_eval(model, dict(zip(keys, base)), data, batch_size, device)
        state["receiver"] = model_eval(model, dict(zip(keys, recv)), data, batch_size, device)
        state["rows"] = {}
        save(partial, state)
    for j in range(count):
        if j == idx:
            continue
        for lam in config["lambdas"]:
            tag = f"{j}:{lam}"
            if tag in state["rows"]:
                continue
            weights = added(recv, stacks, coeff_vector(count, [j], lam, device))
            state["rows"][tag] = model_eval(
                model, dict(zip(keys, weights)), data, batch_size, device
            )
        save(partial, state)
    save(out, state)
    partial.unlink(missing_ok=True)


def measure_multi(root, config, device, idx):
    root = Path(root)
    name, task, _ = specs(config)[idx]
    out = root / "multi" / f"{name}.pt"
    if out.exists():
        return
    model, keys, _, recv, stacks = context(root, config, device, idx)
    data = split(root, task, "heldout")
    n = common_eval(root)
    indices = torch.arange(n)
    count = len(stacks[0])
    G = gram(stacks).cpu()
    batch_size = config["eval_batch"]
    partial = out.with_suffix(".partial.pt")
    pair = load(root / "pair" / f"{name}.pt")
    state = load(partial) if partial.exists() else {"rows": {}, "single": {}, "n": n}
    baseline = pair["receiver"][0][:n]

    def single(j, beta):
        key = f"{j}:{beta:.12g}"
        plain = f"{j}:{beta}"
        if plain in pair["rows"]:
            return float((pair["rows"][plain][0][:n] - baseline).double().mean())
        if key not in state["single"]:
            weights = added(recv, stacks, coeff_vector(count, [j], beta, device))
            loss, _, _ = model_eval(
                model, dict(zip(keys, weights)), data, batch_size, device, indices
            )
            state["single"][key] = float((loss - baseline).double().mean())
        return state["single"][key]

    for group_idx, group in enumerate(choose_sets(config, idx)):
        ids = group["ids"]
        protocols = ("add", "average", "norm") if group["controls"] else ("add",)
        for protocol in protocols:
            scale = scale_for(protocol, ids, G)
            for lam in config["multi_lambdas"]:
                tag = f"{group_idx}:{protocol}:{lam}"
                if tag in state["rows"]:
                    continue
                beta = lam * scale
                weights = added(recv, stacks, coeff_vector(count, ids, beta, device))
                loss, p, y = model_eval(
                    model, dict(zip(keys, weights)), data, batch_size, device, indices
                )
                state["rows"][tag] = {
                    **group,
                    "config_id": group_idx,
                    "protocol": protocol,
                    "lambda": lam,
                    "beta": beta,
                    "I_joint": float((loss - baseline).double().mean()),
                    "I_pair": sum(single(j, beta) for j in ids),
                    "accuracy": float((p == y).float().mean()),
                    "update_norm": abs(beta) * float(G[ids][:, ids].sum().clamp_min(0).sqrt()),
                }
        save(partial, state)
    save(out, state)
    partial.unlink(missing_ok=True)
