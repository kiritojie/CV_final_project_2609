"""Exploratory follow-up motivated by the four-view dip in the first evaluation."""

import argparse
import json
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from evaluate import check_split, object_groups, paired_interval, write_table
from features import get_split, load_features
from model import load_head, predict_groups
from prepare import REFERENCE, ROOT


def rotate(offsets):
    """All starts receive equal weight. The square has three unique rotations."""
    return [tuple((start + i) % 12 for i in offsets) for start in range(12)]


def compare_quartets(x, y, heads):
    """Count how many opposite camera pairs occur in each set of four."""
    groups = list(combinations(range(12), 4))
    accuracies = []
    for head in heads:
        pred = predict_groups(head, x, groups)
        accuracies.append((pred == y[:, None]).float().mean(dim=0).cpu().numpy())
    rows = []
    for i, group in enumerate(groups):
        opposite = sum(b - a == 6 for a, b in combinations(group, 2))
        angles = " ".join(str(30*k) for k in group)
        rows.append(dict(degrees=angles, opposite_pairs=opposite,
                         accuracy=float(np.mean([v[i] for v in accuracies]))))
    return rows


def run(name):
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_features()
    check_split(data, config)
    rows = []
    comparisons = {}
    layouts = {"square": [0, 3, 6, 9], "triangle_plus_one": [0, 2, 4, 8]}
    for split in ["val", "test"]:
        x, y, ids = get_split(data, split, device)
        effects = []
        heads = []
        for seed in config["seeds"]:
            model = load_head(folder / f"max4_s{seed}.pt", device)
            heads.append(model)
            rates = {}
            for layout, offsets in layouts.items():
                groups = rotate(offsets)
                pred = predict_groups(model, x, groups)
                rates[layout] = (pred == y[:, None]).float().mean(1).cpu().numpy()
                # 对六对视角取余弦相似度，作为描述性线索。
                z = F.normalize(x[:, groups], dim=-1)
                pairs = torch.triu_indices(4, 4, 1, device=device)
                similarity = (z @ z.transpose(-1, -2))[:, :, pairs[0], pairs[1]].mean()
                rows.append(dict(split=split, seed=seed, layout=layout,
                                 accuracy=float(rates[layout].mean()), cosine=similarity.item()))
            effects.append(rates["triangle_plus_one"] - rates["square"])
        d = np.mean(effects, axis=0)
        interval, equal_groups = paired_interval(d, object_groups(ids), config)
        comparisons[split] = dict(n=len(ids), change=float(d.mean()),
                                  interval=interval, equal_groups=equal_groups)
        write_table(folder / f"quartets_{split}.csv", compare_quartets(x, y, heads))
    write_table(folder / "followup.csv", rows)
    (folder / "followup.json").write_text(json.dumps(comparisons, indent=2))
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=REFERENCE)
    run(parser.parse_args().name)
