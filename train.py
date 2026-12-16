import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from common import HEADS, batches, head, js, load, model_eval, save, seed, specs, split
from lora import LoRALinear


def build(config, device, task, root=None):
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model"],
        revision=config["revision"],
        num_labels=3 if head(task) == "nli" else 2,
        attn_implementation="eager",
    )
    model = model.to(device).requires_grad_(False).eval()
    if root is not None:
        model.classifier.load_state_dict(load(Path(root) / "heads" / f"{head(task)}.pt")["head"])
    return model


def modules(model):
    out = {
        n: m
        for n, m in model.named_modules()
        if n.endswith((".attention.self.query", ".attention.self.value"))
        and isinstance(m, nn.Linear)
    }
    if len(out) != 24:
        raise RuntimeError(f"Expected 24 projections, got {len(out)}")
    return out


def feature_cache(root, config, device, idx):
    task = config["tasks"][idx]
    root = Path(root)
    seed(config["data_seed"])
    model = build(config, device, task)
    for split_name in ("head", "validation"):
        path = root / "features" / task / f"{split_name}.pt"
        if path.exists():
            continue
        data = split(root, task, split_name)
        features = []
        labels = []
        with torch.no_grad():
            for x, y in batches(data, config["eval_batch"], device):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    z = model.roberta(**x).last_hidden_state[:, 0]
                features.append(z.float().cpu())
                labels.append(y.cpu())
        save(path, {"x": torch.cat(features), "y": torch.cat(labels)})


def fit(
    root,
    config,
    device,
    name,
    model,
    trainable,
    train_batches,
    validate,
    epochs,
    lr,
    steps,
    seed_value,
):
    root = Path(root)
    resume = root / "training" / name / "resume.pt"
    best = resume.parent / "best.pt"
    optimizer = torch.optim.AdamW(trainable.values(), lr=lr, weight_decay=config["weight_decay"])
    total = epochs * steps
    warmup = max(1, int(0.06 * total))

    def multiplier(k):
        if k < warmup:
            return (k + 1) / warmup
        return 0.1 + 0.9 * 0.5 * (
            1 + math.cos(math.pi * min(1, (k - warmup) / max(1, total - warmup)))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    history = []
    best_loss = float("inf")
    stale_epochs = 0
    if resume.exists():
        state = load(resume)
        with torch.no_grad():
            for k, v in trainable.items():
                v.copy_(state["parameters"][k])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        best_loss = state["best_loss"]
        stale_epochs = state["stale"]
    for epoch in range(len(history) + 1, epochs + 1):
        if epoch > config["min_epochs"] and stale_epochs >= config["patience"]:
            break
        seed(seed_value + epoch)
        model.train()
        n = 0
        loss_sum = 0
        for logits_fn, y in train_batches(epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z = logits_fn()
                loss = F.cross_entropy(z, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss: {name}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0)
            optimizer.step()
            scheduler.step()
            n += len(y)
            loss_sum += float(loss.detach()) * len(y)
        model.eval()
        val_loss, val_accuracy = validate()
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Nonfinite validation loss: {name}")
        parameters = {k: v.detach().cpu().clone() for k, v in trainable.items()}
        if val_loss < best_loss:
            best_loss = val_loss
            stale_epochs = 0
            save(best, {"parameters": parameters, "epoch": epoch, "validation_loss": val_loss})
        else:
            stale_epochs += 1
        history.append(
            {
                "epoch": epoch,
                "loss": loss_sum / n,
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
            }
        )
        print(f"{name}: epoch {epoch}, validation loss {val_loss:.4f}", flush=True)
        save(
            resume,
            {
                "parameters": parameters,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "best_loss": best_loss,
                "stale": stale_epochs,
            },
        )
    state = load(best)
    with torch.no_grad():
        for k, v in trainable.items():
            v.copy_(state["parameters"][k])
    js(resume.parent / "history.json", history)
    model.eval()
    return state["epoch"]


def train_head(root, config, device, idx):
    root = Path(root)
    head_type = HEADS[idx]
    out = root / "heads" / f"{head_type}.pt"
    if out.exists():
        return
    seed(config["data_seed"] + idx)
    tasks = [t for t in config["tasks"] if head(t) == head_type]
    from transformers import AutoConfig
    from transformers.models.roberta.modeling_roberta import RobertaClassificationHead

    model_config = AutoConfig.from_pretrained(
        config["model"], revision=config["revision"], num_labels=3 if head_type == "nli" else 2
    )
    model = RobertaClassificationHead(model_config).to(device)

    def features(s):
        ds = [load(root / "features" / t / f"{s}.pt") for t in tasks]
        return torch.cat([d["x"] for d in ds]).to(device), torch.cat([d["y"] for d in ds]).to(
            device
        )

    x, y = features("head")
    xv, yv = features("validation")
    batch_size = config["head_batch"]

    def train_batches(epoch):
        for ids in torch.randperm(len(y), device=device).split(batch_size):
            yield lambda ids=ids: model(x[ids, None, :]), y[ids]

    @torch.no_grad()
    def validate():
        z = torch.cat([model(xx[:, None, :]) for xx in xv.split(batch_size)])
        return float(F.cross_entropy(z, yv)), float((z.argmax(-1) == yv).float().mean())

    epoch = fit(
        root,
        config,
        device,
        "head_" + head_type,
        model,
        dict(model.named_parameters()),
        train_batches,
        validate,
        config["head_epochs"],
        config["head_lr"],
        math.ceil(len(y) / batch_size),
        config["data_seed"] + idx,
    )
    save(
        out,
        {"head": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "best_epoch": epoch},
    )


def train_adapter(root, config, device, idx):
    root = Path(root)
    name, task, adapter_seed = specs(config)[idx]
    out = root / "adapters" / f"{name}.pt"
    if out.exists():
        return
    seed(adapter_seed)
    model = build(config, device, task, root)
    projections = modules(model)
    layers = {}
    for k, m in projections.items():
        layer = LoRALinear(m, config["rank"], config["alpha"], config["dropout"])
        model.set_submodule(k, layer)
        layers[k] = layer
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if set(trainable) != {f"{k}.{suffix}" for k in layers for suffix in ("lora_A", "lora_B")}:
        raise RuntimeError("Unexpected trainable parameters")
    train_data = split(root, task, "train")
    validation_data = split(root, task, "validation")
    batch_size = config["train_batch"]

    def train_batches(epoch):
        model.eval()
        for layer in layers.values():
            layer.dropout.train()
        for x, y in batches(train_data, batch_size, device, shuffle_seed=adapter_seed + epoch):
            yield lambda x=x: model(**x).logits, y

    def validate():
        losses, p, y = model_eval(model, {}, validation_data, config["eval_batch"], device)
        return float(losses.mean()), float((p == y).float().mean())

    epoch = fit(
        root,
        config,
        device,
        name,
        model,
        trainable,
        train_batches,
        validate,
        config["adapter_epochs"],
        config["adapter_lr"],
        math.ceil(len(train_data["labels"]) / batch_size),
        adapter_seed,
    )
    save(
        out,
        {
            "factors": {
                k: {"A": layer.lora_A.detach().cpu(), "B": layer.lora_B.detach().cpu()}
                for k, layer in layers.items()
            },
            "best_epoch": epoch,
            "task": task,
            "seed": adapter_seed,
        },
    )
