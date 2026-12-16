from pathlib import Path

import torch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import NLI, cal_order, category, classification_metrics, common_eval, load, specs, split

COSINES = ["parameter", "fisher", "functional"]
PRED = ["first", "second_g", "second_h", "combined_g", "combined_h", "zero"]


def mean(x):
    return float(x.double().mean())


def cos_from_gram(K, i):
    den = (K[i, i].clamp_min(0) * K.diag().clamp_min(0)).sqrt()
    return torch.where(den > 0, K[i] / den, torch.nan)


def coefficients(ggn, indices, receiver_idx):
    a = ggn["a"][indices].double().mean(0)
    K = ggn["K"][indices].double().mean(0)
    dot = ggn["fisher_dot"][indices].double().sum(0)
    norm = ggn["fisher_norm"][indices].double().sum(0)
    den = (norm[receiver_idx] * norm).clamp_min(0).sqrt()
    fisher_cosine = torch.where(den > 0, dot / den, torch.nan)
    functional_cosine = ggn["functional"][indices].double().mean(0)
    return a, K, fisher_cosine, functional_cosine


def pred(a, g, h, lam):
    return {
        "first": lam * a,
        "second_g": 0.5 * lam**2 * g,
        "second_h": 0.5 * lam**2 * h,
        "combined_g": lam * a + 0.5 * lam**2 * g,
        "combined_h": lam * a + 0.5 * lam**2 * h,
        "zero": 0.0,
    }


def rho(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def metrics(measured, predicted, loss=True):
    measured = np.asarray(measured)
    predicted = np.asarray(predicted)
    valid = np.isfinite(measured) & np.isfinite(predicted)
    measured = measured[valid]
    predicted = predicted[valid]
    if not len(measured):
        return dict(n=0)
    result = {
        "n": len(measured),
        "spearman": rho(measured, predicted),
        "pearson": (
            float(pearsonr(measured, predicted).statistic)
            if len(measured) > 2 and np.ptp(predicted) > 0 and np.ptp(measured) > 0
            else np.nan
        ),
    }
    if loss:
        error = predicted - measured
        positive = measured > 0
        pred_positive = predicted > 0
        result.update(
            mae=np.abs(error).mean(),
            rmse=np.sqrt(np.mean(error * error)),
            bias=error.mean(),
            sign_accuracy=(positive == pred_positive).mean(),
            balanced_accuracy=(
                (float(pred_positive[positive].mean()) + float((~pred_positive[~positive]).mean()))
                / 2
                if positive.any() and (~positive).any()
                else np.nan
            ),
        )
    return result


def summaries(frame, groups, methods, y="measured"):
    rows = []
    for key, d in frame.groupby(groups, dropna=False, sort=False):
        key = (key,) if not isinstance(key, tuple) else key
        for m in methods:
            if m not in d:
                continue
            rows.append(
                {**dict(zip(groups, key)), "predictor": m, **metrics(d[y], d[m], m not in COSINES)}
            )
    return pd.DataFrame(rows)


def task_bootstrap(d, methods, config, multi=False):
    tasks = sorted(d.receiver_task.unique())
    rng = np.random.default_rng(config["data_seed"])
    repeats = config["bootstrap_repeats"]
    records = []
    receivers = d.receiver_task.to_numpy()
    incoming = d.incoming_task.to_numpy() if not multi else None
    y = d["I_joint" if multi else "measured"].to_numpy()
    predictions = {m: d[m].to_numpy() for m in methods}
    base = "add_g" if multi else "combined_g"
    comp = "joint_g" if multi else "combined_h"
    vals = {m: {"spearman": [], "mae": []} for m in methods}
    differences = []
    for _ in range(repeats):
        sampled = rng.choice(tasks, len(tasks), replace=True)
        counts = {t: int((sampled == t).sum()) for t in tasks}
        weights = np.array([counts.get(t, 0) for t in receivers])
        if not multi:
            weights *= np.array(
                [1 if a == b else counts.get(b, 0) for a, b in zip(receivers, incoming)]
            )
        ids = np.repeat(np.arange(len(d)), weights)
        if not len(ids):
            continue
        for m, x in predictions.items():
            ok = np.isfinite(x[ids]) & np.isfinite(y[ids])
            xx = x[ids][ok]
            yy = y[ids][ok]
            vals[m]["spearman"].append(rho(yy, xx))
            if m not in COSINES and len(xx):
                vals[m]["mae"].append(np.abs(xx - yy).mean())
        if base in predictions and comp in predictions:
            differences.append(
                np.mean(
                    np.abs(predictions[comp][ids] - y[ids])
                    - np.abs(predictions[base][ids] - y[ids])
                )
            )
    for m, v in vals.items():
        for metric, vs in v.items():
            vs = np.asarray(vs)
            vs = vs[np.isfinite(vs)]
            if len(vs):
                records.append(
                    {
                        "predictor": m,
                        "metric": metric,
                        "low": np.quantile(vs, 0.025),
                        "high": np.quantile(vs, 0.975),
                        "valid_reps": len(vs),
                    }
                )
    if differences:
        records.append(
            {
                "predictor": f"{comp} minus {base}",
                "metric": "paired_mae_difference",
                "low": np.quantile(differences, 0.025),
                "high": np.quantile(differences, 0.975),
                "valid_reps": len(differences),
            }
        )
    return records


def main(root, c):
    root = Path(root)
    res = root / "results"
    fig = root / "figures"
    res.mkdir(exist_ok=True)
    fig.mkdir(exist_ok=True)
    ss = specs(c)
    n_eval = common_eval(root)
    pair = []
    cal = []
    multi = []
    residual = []
    dist = []
    individual = []
    checks = []
    for i, (name, t, seedv) in enumerate(ss):
        g = load(root / "ggn" / f"{name}.pt")
        h = load(root / "exact" / f"{name}.pt")
        p = load(root / "pair" / f"{name}.pt")
        m = load(root / "multi" / f"{name}.pt")
        diag = load(root / "diagnostics" / f"{name}.pt")
        n = len(g["y"])
        ix = h["indices"]
        a, K, f, fun = coefficients(g, ix, i)
        H = h["H"][-1].double()
        pc = cos_from_gram(g["parameter_gram"].double(), i)
        incoming = [j for j in range(len(ss)) if j != i]
        err = float((a[incoming] - h["A"][-1, incoming]).abs().max())
        if not torch.allclose(a[incoming], h["A"][-1, incoming].double(), atol=3e-4, rtol=5e-3):
            raise RuntimeError(f"Aggregate exact slope does not match GGN JVP for {name}: {err}")
        checks.append(
            {
                "receiver": name,
                "exact_n": len(ix),
                "max_slope_error": err,
                "hessian_asymmetry": h["relative_asymmetry"],
            }
        )
        for kind in ("reference", "receiver"):
            l, pr, y = p[kind]
            individual.append(
                {
                    "receiver": name,
                    "task": t,
                    "seed": seedv,
                    "model": kind,
                    "n": len(y),
                    "loss": mean(l),
                    **classification_metrics(pr, y),
                }
            )
        for j, (jn, u, js_) in enumerate(ss):
            if j == i:
                continue
            ident = {
                "receiver": name,
                "incoming": jn,
                "receiver_task": t,
                "incoming_task": u,
                "receiver_seed": seedv,
                "incoming_seed": js_,
                "category": category(t, u),
            }
            av = float(a[j])
            q = float(K[j, j])
            qh = float(H[j, j])
            for lam in c["lambdas"]:
                measured = p["rows"][f"{j}:{lam}"][0] - p["receiver"][0]
                pair.append(
                    {
                        **ident,
                        "lambda": lam,
                        "n_cal": len(ix),
                        "n_heldout": n_eval,
                        "measured": mean(measured[:n_eval]),
                        "measured_full": mean(measured),
                        "A": av,
                        "Q_G": q,
                        "Q_H": qh,
                        "Q_network": qh - q,
                        "network_contribution": 0.5 * lam**2 * (qh - q),
                        "parameter": float(pc[j]),
                        "fisher": float(f[j]),
                        "functional": float(fun[j]),
                        **pred(av, q, qh, lam),
                    }
                )
        for repeat in range(c["calibration_repeats"]):
            order = cal_order(c, t, n, repeat)
            for sz in c["calibration_sizes"]:
                if sz > n:
                    continue
                aa, kk, ff, fu = coefficients(g, order[:sz], i)
                hh = (
                    h["H"][h["sizes"].index(sz)].double()
                    if repeat == 0 and sz in h["sizes"]
                    else None
                )
                for j in incoming:
                    jn, u, _ = ss[j]
                    for lam in c["lambdas"]:
                        y = mean((p["rows"][f"{j}:{lam}"][0] - p["receiver"][0])[:n_eval])
                        cal.append(
                            {
                                "receiver": name,
                                "incoming": jn,
                                "receiver_task": t,
                                "incoming_task": u,
                                "category": category(t, u),
                                "repeat": repeat,
                                "n_cal": sz,
                                "lambda": lam,
                                "measured": y,
                                "parameter": float(pc[j]),
                                "fisher": float(ff[j]),
                                "functional": float(fu[j]),
                                **pred(
                                    float(aa[j]),
                                    float(kk[j, j]),
                                    float(hh[j, j]) if hh is not None else np.nan,
                                    lam,
                                ),
                            }
                        )
        for row in m["rows"].values():
            ids = row["ids"]
            beta = row["beta"]
            lin = beta * float(a[ids].sum())
            gsub = K[ids][:, ids]
            hsub = H[ids][:, ids]
            ag = lin + 0.5 * beta**2 * float(gsub.diag().sum())
            jg = lin + 0.5 * beta**2 * float(gsub.sum())
            ah = lin + 0.5 * beta**2 * float(hsub.diag().sum())
            jh = lin + 0.5 * beta**2 * float(hsub.sum())
            multi.append(
                {
                    **row,
                    "receiver": name,
                    "receiver_task": t,
                    "receiver_seed": seedv,
                    "n_heldout": m["n"],
                    "incoming_names": ";".join(ss[j][0] for j in ids),
                    "ids": ";".join(map(str, ids)),
                    "categories": ";".join(row["categories"]),
                    "add_g": ag,
                    "joint_g": jg,
                    "add_h": ah,
                    "joint_h": jh,
                    "nonadd_measured": row["I_joint"] - row["I_pair"],
                    "nonadd_g": jg - ag,
                    "nonadd_h": jh - ah,
                    "abs_error_add_g": abs(ag - row["I_joint"]),
                    "abs_error_joint_g": abs(jg - row["I_joint"]),
                    "abs_error_add_h": abs(ah - row["I_joint"]),
                    "abs_error_joint_h": abs(jh - row["I_joint"]),
                }
            )
        for row in diag["residual"]:
            j = row["incoming"]
            jr = ss[j]
            lam = row["lambda"]
            held = (
                mean((p["rows"][f"{j}:{lam}"][0] - p["receiver"][0])[:n_eval])
                if f"{j}:{lam}" in p["rows"]
                else np.nan
            )
            residual.append(
                {
                    **row,
                    "receiver": name,
                    "receiver_task": t,
                    "incoming": jr[0],
                    "incoming_task": jr[1],
                    "measured_heldout": held,
                    "sampling_gap": held - row["measured"],
                }
            )
        for row in diag["distribution"]:
            j = row["incoming"]
            jr = ss[j]
            lam = row["lambda"]
            dist.append(
                {
                    **row,
                    "receiver": name,
                    "receiver_task": t,
                    "incoming": jr[0],
                    "incoming_task": jr[1],
                    "source_category": (
                        "receiver"
                        if row["source"] == t
                        else (
                            "mixed"
                            if row["source"] == "mixed"
                            else (
                                "other_genre"
                                if row["source"] in NLI[:5] and t in NLI[:5]
                                else "other_nli_dataset"
                            )
                        )
                    ),
                    "measured": mean((p["rows"][f"{j}:{lam}"][0] - p["receiver"][0])[:n_eval]),
                }
            )
    frames = {
        k: pd.DataFrame(v)
        for k, v in [
            ("pairwise", pair),
            ("calibration", cal),
            ("multi", multi),
            ("residual", residual),
            ("distribution", dist),
            ("individual", individual),
            ("numerics", checks),
        ]
    }
    for k, v in frames.items():
        v.to_csv(res / f"{k}.csv", index=False)
    p = frames["pairwise"]
    ca = frames["calibration"]
    m = frames["multi"]
    expected = len(ss) * (len(ss) - 1) * len(c["lambdas"])
    assert len(p) == expected, (len(p), expected)
    methods = COSINES + PRED
    for groups, name in [
        (["lambda"], "pooled"),
        (["lambda", "category"], "category"),
        (["lambda", "receiver_task"], "receiver"),
        (["lambda", "receiver_seed"], "seed"),
    ]:
        summaries(p, groups, methods).to_csv(res / f"pair_metrics_{name}.csv", index=False)
    max_common = min(
        max(
            sz
            for sz in c["calibration_sizes"]
            if sz <= len(split(root, t, "calibration")["labels"])
        )
        for t in c["tasks"]
    )
    ca["large"] = ~ca.receiver_task.isin(["cola", "mrpc"])
    calout = []
    for name, sub in [
        ("all_common", ca[ca.n_cal <= max_common]),
        ("large", ca[ca.large]),
        ("cola", ca[ca.receiver_task == "cola"]),
        ("mrpc", ca[ca.receiver_task == "mrpc"]),
    ]:
        v = summaries(sub, ["n_cal", "repeat", "lambda"], methods)
        v["population"] = name
        calout.append(v)
    pd.concat(calout).to_csv(res / "calibration_metrics.csv", index=False)
    mm = ["I_pair", "add_g", "joint_g", "add_h", "joint_h"]
    summaries(m, ["protocol", "m", "lambda"], mm, "I_joint").to_csv(
        res / "multi_metrics.csv", index=False
    )
    summaries(m, ["protocol", "m", "lambda"], ["nonadd_g", "nonadd_h"], "nonadd_measured").to_csv(
        res / "nonadditivity_metrics.csv", index=False
    )
    summaries(m, ["protocol", "m", "lambda", "same_head"], mm, "I_joint").to_csv(
        res / "multi_diversity_metrics.csv", index=False
    )
    d = frames["distribution"]
    if len(d):
        summaries(d, ["lambda", "source_category"], ["prediction"]).to_csv(
            res / "distribution_metrics.csv", index=False
        )
    ci = []
    for lam in c["multi_lambdas"]:
        for row in task_bootstrap(p[p["lambda"] == lam], methods, c):
            ci.append({"experiment": "pair", "lambda": lam, "m": 0, **row})
        for size, dd in m[(m["lambda"] == lam) & (m.protocol == "add")].groupby("m"):
            for row in task_bootstrap(dd, mm, c, True):
                ci.append({"experiment": "multi", "lambda": lam, "m": size, **row})
    pd.DataFrame(ci).to_csv(res / "bootstrap.csv", index=False)

    def plot_lines(frame, x, metric, methods, path):
        fig_, ax = plt.subplots(figsize=(7, 4.3))
        for method in methods:
            dd = frame[frame.predictor == method].groupby(x)[metric].mean()
            ax.plot(dd.index, dd.values, marker="o", label=method)
        ax.set(xlabel=x, ylabel=metric)
        ax.legend(fontsize=8, ncol=2)
        fig_.tight_layout()
        fig_.savefig(fig / path, dpi=200)
        plt.close(fig_)

    pm = summaries(p, ["lambda"], methods)
    plot_lines(pm, "lambda", "spearman", methods, "pair_spearman.png")
    plot_lines(pm, "lambda", "mae", PRED, "pair_mae.png")
    cmet = pd.concat(calout)
    plot_lines(
        cmet[(cmet.population == "all_common") & (cmet["lambda"] == 1)],
        "n_cal",
        "mae",
        ["combined_g", "combined_h"],
        "calibration_mae.png",
    )
    met = summaries(m[(m.protocol == "add") & (m["lambda"] == 1)], ["m"], mm, "I_joint")
    plot_lines(met, "m", "mae", mm, "multi_mae.png")
    fig_, ax = plt.subplots(figsize=(7, 4.3))
    dd = m[(m.protocol == "add") & (m["lambda"] == 1)].groupby("m")
    for k in ["I_joint", "I_pair", "joint_g", "joint_h"]:
        ax.plot(dd[k].mean().index, dd[k].mean().values, marker="o", label=k)
    ax.legend()
    ax.set(xlabel="Incoming adapters", ylabel="Mean interference")
    fig_.tight_layout()
    fig_.savefig(fig / "multi_interference.png", dpi=200)
    plt.close(fig_)
    fig_, ax = plt.subplots(figsize=(7, 4.3))
    dd = frames["residual"]
    for k in ["residual_g", "residual_h"]:
        v = dd.groupby("lambda")[k].apply(lambda x: np.median(np.abs(x)))
        ax.loglog(v.index, v.values, marker="o", label=k)
    ax.legend()
    ax.set(xlabel="Merge strength", ylabel="Median absolute same-sample residual")
    fig_.tight_layout()
    fig_.savefig(fig / "residual_scaling.png", dpi=200)
    plt.close(fig_)
    for lam in c["multi_lambdas"]:
        dd = p[p["lambda"] == lam]
        pivot = dd.pivot_table(index="receiver_task", columns="incoming_task", values="measured")
        fig_, ax = plt.subplots(figsize=(9, 7))
        im = ax.imshow(pivot.values, aspect="auto", cmap="coolwarm")
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=70)
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.set(xlabel="Incoming", ylabel="Receiving")
        fig_.colorbar(im, ax=ax, label="Measured CE change")
        fig_.tight_layout()
        fig_.savefig(fig / f"interference_heatmap_{lam}.png", dpi=200)
        plt.close(fig_)
    (res / "summary.md").write_text(
        f'# V6 completed analysis\n\nAdapters: {len(ss)}; ordered pairs: {len(ss)*(len(ss)-1)}; pair-strength observations: {len(p)}; multi observations: {len(m)}.\n\nCommon heldout: {n_eval}. Primary pairwise GGN/exact comparison uses same fixed calibration subset (up to {c["exact_n"]}). Exact size sweep uses one nested draw; GGN uses {c["calibration_repeats"]}. All loss differences are in natural-log CE units. Raw cosine is ranked, not interpreted as CE. Cluster bootstrap is conditional on the fixed task pool and is descriptive with two training seeds; no claim of independent pairs. Multi bootstrap clusters by receiver task, conditional on sampled configurations.\n\nSee CSVs and figures.\n'
    )
