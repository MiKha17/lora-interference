import hashlib
import json
import math
import os
import random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

NLI = ("fiction", "government", "telephone", "travel", "slate", "snli", "anli")
HEADS = ("nli", "sst2", "qqp", "qnli", "cola", "mrpc")
SPLITS = ("head", "train", "validation", "calibration", "heldout")


def head(task):
    return "nli" if task in NLI else task


def specs(c):
    return [(f"{t}_seed{s}", t, s) for t in c["tasks"] for s in c["seeds"]]


def category(a, b):
    if a == b:
        return "same_domain"
    if a in NLI[:5] and b in NLI[:5]:
        return "cross_genre"
    if a in NLI and b in NLI:
        return "cross_nli_dataset"
    if (a in NLI) != (b in NLI):
        return "cross_nli_binary"
    return "cross_binary"


def atomic(path, fn):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fn(tmp)
    os.replace(tmp, path)


def save(path, obj):
    atomic(path, lambda p: torch.save(obj, p))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def js(path, obj):
    atomic(path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n"))


def init_run(root, config):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    c = json.loads(Path(config).read_text())
    p = root / "config.json"
    if p.exists() and json.loads(p.read_text()) != c:
        raise RuntimeError("Config differs; use a fresh run directory")
    if not p.exists():
        js(p, c)
    return c


def seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def stable_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def setup(device, threads):
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return torch.device(device)


def split(root, t, s):
    return load(Path(root) / "data" / t / (s + ".pt"))


def batches(data, bs, device, indices=None, shuffle_seed=None):
    n = len(data["labels"])
    ix = torch.arange(n) if indices is None else torch.as_tensor(indices, dtype=torch.long)
    if shuffle_seed is not None:
        ix = ix[torch.randperm(len(ix), generator=torch.Generator().manual_seed(shuffle_seed))]
    for ids in ix.split(bs):
        tok = data["input_ids"][ids]
        width = int(data["lengths"][ids].max())
        width = min(tok.shape[1], ((width + 7) // 8) * 8)
        tok = tok[:, :width].long().to(device)
        y = data["labels"][ids].long().to(device)
        yield {"input_ids": tok, "attention_mask": tok.ne(1).long()}, y


def cal_order(c, task, n, repeat=0):
    return torch.randperm(
        n, generator=torch.Generator().manual_seed(stable_seed(c["data_seed"], task, "cal", repeat))
    )


def common_eval(root):
    return json.loads((Path(root) / "data/manifest.json").read_text())["common_heldout"]


def model_eval(model, weights, data, bs, device, indices=None):
    from torch.func import functional_call

    losses = []
    pred = []
    labels = []
    with torch.no_grad():
        for x, y in batches(data, bs, device, indices):
            z = functional_call(model, weights, (), x).logits
            losses.append(F.cross_entropy(z, y, reduction="none").cpu())
            pred.append(z.argmax(-1).cpu())
            labels.append(y.cpu())
    return torch.cat(losses), torch.cat(pred), torch.cat(labels)


def classification_metrics(pred, y):
    p = pred.long()
    y = y.long()
    out = {"accuracy": float((p == y).float().mean())}
    if int(y.max()) <= 1:
        tp = int(((p == 1) & (y == 1)).sum())
        tn = int(((p == 0) & (y == 0)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        out["f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
        out["mcc"] = (tp * tn - fp * fn) / max(
            1, math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        )
    return out
