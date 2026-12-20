"""Keep two cameras and compare the two possible third views on validation desks."""

import argparse
import csv
import json
from pathlib import Path

import torch

from desk_angles import desk_features
from model import load_head
from prepare import CLASSES, ROOT
from tools.check_swap import check, compare, RUN, read_rows


def camera_groups(start):
    # 保留起点和起点 +60°。12 个相机位置，每格是 30°。
    a = start
    b = (start + 2) % 12
    near = (start + 1) % 12
    far = (start + 6) % 12
    return {"adjacent": [a, near, b], "pair": [a, b], "opposite": [a, b, far]}


@torch.no_grad()
def predict(model, x, indices):
    # 三种输入都用同一个三视角分类头。少一张图时仍然沿视角维取最大值。
    scores = model(x[:, indices])
    labels = scores.argmax(dim=1)
    probabilities = torch.softmax(scores, dim=1)
    desk = CLASSES.index("desk")
    return labels.tolist(), probabilities[:, desk].tolist()


def measure(name, source):
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    x, ids = desk_features(config, source)
    rows = []
    for seed in config["seeds"]:
        model = load_head(folder / f"max3_s{seed}.pt")
        for start in range(12):
            groups = camera_groups(start)
            outputs = {}
            for layout, indices in groups.items():
                outputs[layout] = predict(model, x, indices)

            for i, obj in enumerate(ids):
                row = dict(id=obj, seed=seed, start=start * 30, truth="desk")
                for layout, (labels, probabilities) in outputs.items():
                    row[layout] = CLASSES[labels[i]]
                    row["p_desk_" + layout] = f"{probabilities[i]:.6f}"
                rows.append(row)
    return rows


def run(name=RUN, source="pack", save=False):
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("Choose one main run under runs/")
    torch.set_num_threads(2)
    rows = measure(name, source)
    file = ROOT / "experiments/desk_swap" / name / "decisions.csv"
    if file.exists():
        compare(rows, read_rows(file))
        print(f"Matched {len(rows)} rows and all desk probabilities.")
    elif save:
        # 先和原始三视角记录核对，确认没有读错权重再保存。
        check(name, rows)
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print("Saved", file)
        return
    check(name, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=RUN)
    parser.add_argument("--from-cache", action="store_true", help="Read the complete feature cache")
    parser.add_argument("--save", action="store_true", help="Record a new study without replacing an old one")
    args = parser.parse_args()
    run(args.name, "cache" if args.from_cache else "pack", args.save)
