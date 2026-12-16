from collections import defaultdict
import hashlib
import random
from pathlib import Path

import torch
from common import NLI, SPLITS, js, save


def normalize(s):
    return " ".join(s.casefold().split())


def key(s):
    return hashlib.sha256(normalize(s).encode()).hexdigest()


def source_rows(dataset, split_name, fields, nli=False, genre=None):
    labels = dataset.features["label"].names
    for idx, row in enumerate(dataset):
        if genre is not None and row["genre"].lower() != genre:
            continue
        label = int(row["label"])
        if not 0 <= label < len(labels):
            continue
        if nli:
            name = labels[label].lower()
            label = ["entailment", "neutral", "contradiction"].index(name)
        texts = [str(row[f]) for f in fields]
        if not all(normalize(t) for t in texts):
            continue
        if not nli and fields[0] != "question" and len(texts) == 2:
            group_id = key("\x1f".join(sorted(map(normalize, texts))))
        else:
            group_id = key(texts[0])
        pair_id = key("\x1f".join(map(normalize, texts)))
        yield (texts, label, group_id, pair_id, f"{split_name}:{idx}")


def groups(rows, rng, blocked):
    by_group = defaultdict(list)
    seen = set()
    for row in rows:
        if row[2] in blocked or row[3] in seen:
            continue
        seen.add(row[3])
        by_group[row[2]].append(row)
    out = list(by_group.values())
    rng.shuffle(out)
    return out


def take(remaining_groups, n, rng):
    rows = []
    while remaining_groups and len(rows) < n:
        group = remaining_groups.pop()
        rng.shuffle(group)
        rows.extend(group)
    rng.shuffle(rows)
    return rows[:n]


def allocate(train, held, cfg, rng, blocked):
    remaining_groups = groups(train, rng, blocked)
    splits = {"heldout": held}
    for split_name in ("validation", "calibration", "head", "train"):
        splits[split_name] = take(remaining_groups, cfg[split_name], rng)
        if not splits[split_name]:
            raise RuntimeError(f"Empty split {split_name}")
        blocked.update(r[2] for r in splits[split_name])
    return splits


def main(root, config):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from huggingface_hub import HfApi

    root = Path(root)
    manifest = root / "data/manifest.json"
    if manifest.exists():
        for task in config["tasks"]:
            for split_name in SPLITS:
                if not (root / "data" / task / (split_name + ".pt")).exists():
                    raise RuntimeError("Incomplete prepared data; remove the manifest and rerun")
        return
    api = HfApi()
    revisions = {}
    sources = {}
    fingerprints = {}

    def fetch(repo, subset=None):
        if repo not in revisions:
            revisions[repo] = api.dataset_info(repo).sha
        ds = (
            load_dataset(repo, subset, revision=revisions[repo])
            if subset
            else load_dataset(repo, revision=revisions[repo])
        )
        fingerprints[f"{repo}/{subset}"] = {k: v._fingerprint for k, v in ds.items()}
        return ds

    multinli = fetch("nyu-mll/multi_nli")
    for task in NLI[:5]:
        sources[task] = (
            list(source_rows(multinli["train"], "train", ("premise", "hypothesis"), True, task)),
            list(
                source_rows(
                    multinli["validation_matched"],
                    "validation_matched",
                    ("premise", "hypothesis"),
                    True,
                    task,
                )
            ),
        )
    del multinli
    snli = fetch("stanfordnlp/snli")
    sources["snli"] = (
        list(source_rows(snli["train"], "train", ("premise", "hypothesis"), True)),
        list(source_rows(snli["test"], "test", ("premise", "hypothesis"), True)),
    )
    del snli
    anli = fetch("facebook/anli")
    sources["anli"] = tuple(
        [r for k in ks for r in source_rows(anli[k], k, ("premise", "hypothesis"), True)]
        for ks in ([f"train_r{i}" for i in (1, 2, 3)], [f"dev_r{i}" for i in (1, 2, 3)])
    )
    del anli
    for task, fields in {
        "sst2": ("sentence",),
        "qqp": ("question1", "question2"),
        "qnli": ("question", "sentence"),
        "cola": ("sentence",),
        "mrpc": ("sentence1", "sentence2"),
    }.items():
        ds = fetch("nyu-mll/glue", task)
        sources[task] = (
            list(source_rows(ds["train"], "train", fields)),
            list(source_rows(ds["validation"], "validation", fields)),
        )
        del ds
    rng = random.Random(config["data_seed"])
    blocked_nli = {r[2] for task in NLI for r in sources[task][1]}
    seen_held_nli = set()
    selected = {}
    for task in config["tasks"]:
        train_rows, eval_rows = sources[task]
        sizes = config.get(task, config["large"])
        heldout = take(
            groups(eval_rows, rng, seen_held_nli if task in NLI else set()), sizes["heldout"], rng
        )
        if task in NLI:
            seen_held_nli.update(r[2] for r in heldout)
        if not heldout:
            raise RuntimeError(f"No heldout examples for {task}")
        blocked = blocked_nli if task in NLI else {r[2] for r in eval_rows}
        selected[task] = allocate(train_rows, heldout, sizes, rng, blocked)
    large = [task for task in config["tasks"] if task not in ("cola", "mrpc")]
    for split_name in SPLITS:
        n = min(len(selected[task][split_name]) for task in large)
        for task in large:
            selected[task][split_name] = selected[task][split_name][:n]
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"], revision=config["revision"], use_fast=True
    )
    assert tokenizer.pad_token_id == 1
    counts = {}
    provenance = {}
    for task, splits in selected.items():
        counts[task] = {}
        provenance[task] = {}
        for split_name, rows in splits.items():
            chunks = []
            lengths = []
            for start in range(0, len(rows), 1024):
                batch_rows = rows[start : start + 1024]
                a = [r[0][0] for r in batch_rows]
                b = [r[0][1] for r in batch_rows] if len(batch_rows[0][0]) == 2 else None
                encoded = tokenizer(
                    a,
                    b,
                    truncation=True,
                    max_length=config["max_length"],
                    padding="max_length",
                    return_tensors="pt",
                )
                chunks.append(encoded["input_ids"].int())
                lengths.append(encoded["attention_mask"].sum(1).short())
            save(
                root / "data" / task / (split_name + ".pt"),
                {
                    "input_ids": torch.cat(chunks),
                    "lengths": torch.cat(lengths),
                    "labels": torch.tensor([r[1] for r in rows]),
                    "ids": [r[4] for r in rows],
                },
            )
            counts[task][split_name] = len(rows)
            provenance[task][split_name] = {
                "label_counts": dict(
                    zip(
                        *[
                            x.tolist()
                            for x in torch.tensor([r[1] for r in rows]).unique(return_counts=True)
                        ]
                    )
                ),
                "group_sha256": hashlib.sha256(
                    "".join(sorted({r[2] for r in rows})).encode()
                ).hexdigest(),
            }
        for a in SPLITS:
            for b in SPLITS:
                if a < b and {r[2] for r in splits[a]} & {r[2] for r in splits[b]}:
                    raise RuntimeError(f"Leakage: {task} {a}/{b}")
    js(
        manifest,
        {
            "counts": counts,
            "provenance": provenance,
            "revisions": revisions,
            "fingerprints": fingerprints,
            "common_heldout": min(v["heldout"] for v in counts.values()),
            "common_calibration": min(v["calibration"] for v in counts.values()),
            "group_rule": "NLI premise, QNLI question, paraphrase unordered pair, single text normalized; no guarantee of near-duplicate or individual paraphrase sentence disjointness",
        },
    )
