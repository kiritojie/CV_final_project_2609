"""用同一批验证集书桌，比较三种拍摄角度。"""

import argparse
import csv
import json

import torch

from features import get_split, load_features
from model import load_head, save_torch
from practice import make_layouts
from prepare import CLASSES, ROOT, read_split, split_digest

PACK = ROOT / "samples" / "desk_val.pt"

ANGLES = {
    "adjacent": [0, 30, 60],
    "opposite": [0, 60, 180],
    "uniform": [0, 120, 240],
}


def desk_features(config, source):
    if config["split_sha256"] != split_digest():
        raise ValueError("Check the split used for training")
    if source == "pack":
        data = torch.load(PACK, map_location="cpu", weights_only=True)
        x, ids = data["features"], data["ids"]
    else:
        data = load_features()
        x, y, ids = get_split(data, "val", "cpu")
        desks = [i for i in range(len(y)) if CLASSES[int(y[i])] == "desk"]
        x = x[desks]
        ids = [ids[i] for i in desks]
    for key in ["encoder", "split_sha256"]:
        if data[key] != config[key]:
            raise ValueError("Feature source differs from the training run")
    expected = [r["id"] for r in read_split() if r["split"] == "val" and r["label"] == "desk"]
    if not ids or ids != expected or x.shape != (len(ids), 12, 512) or not torch.isfinite(x).all():
        raise ValueError("Check the desk IDs and features")
    if source == "make":
        save_torch(dict(ids=ids, features=x, encoder=data["encoder"],
                        split_sha256=data["split_sha256"]), PACK)
    return x, ids


@torch.no_grad()
def predict_desks(folder, seeds, x, ids):
    rows = []
    for seed in seeds:
        head = load_head(folder / f"max3_s{seed}.pt")
        for layout, angles in ANGLES.items():
            for turn, group in enumerate(make_layouts(angles)):
                # 只给模型看三张图。转动相机后再单独预测一次。
                pred = head(x[:, group]).argmax(dim=1)
                for obj, label in zip(ids, pred):
                    rows.append(dict(id=obj, truth="desk", seed=seed, layout=layout,
                                     start=turn * 30, a=group[0] * 30, b=group[1] * 30,
                                     c=group[2] * 30, prediction=CLASSES[int(label)]))
    return rows


def count_desks(rows):
    # 把同一张书桌的记录放在一起，避免把不同角度当成不同书桌。
    counts = {}
    for row in rows:
        key = row["id"]
        if key not in counts:
            counts[key] = dict(id=key, trials=0, adjacent=0, opposite=0, uniform=0)
        layout = row["layout"]
        counts[key][layout] += int(row["prediction"] == row["truth"])
        if layout == "opposite":
            counts[key]["trials"] += 1
    return list(counts.values())


def show_results(rows, seeds):
    by_desk = count_desks(rows)
    print(len(by_desk), "validation desks | seed order", seeds)
    for layout in ANGLES:
        correct = []
        for seed in seeds:
            group = [r for r in rows if r["layout"] == layout and r["seed"] == seed]
            correct.append(sum(r["prediction"] == r["truth"] for r in group))
        n = len(rows) // len(ANGLES)
        print(layout, correct, f"mean recall {sum(correct)/n:.2%}")
    for other in ["adjacent", "uniform"]:
        diff = [d["opposite"] - d[other] for d in by_desk]
        print("opposite vs", other, "| more, equal, fewer",
              sum(d > 0 for d in diff), diff.count(0), sum(d < 0 for d in diff))


def save_or_check(path, rows, save):
    if path.exists():
        with path.open(encoding="utf-8") as file:
            expected = list(csv.DictReader(file))
        actual = [{k: str(v) for k, v in row.items()} for row in rows]
        if expected != actual:
            raise ValueError(f"Results differ from {path.name}. The original file was kept.")
        print(f"Matched {len(rows)} rows in {path.name}")
        return
    if not save:
        raise FileNotFoundError(f"Use --save to record a new {path.name}")
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(name, source, save):
    torch.set_num_threads(2)
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    if "max3" not in config["models"] or config["epochs"] < 1:
        raise ValueError("Train the three-view max model first")
    seeds = config["seeds"]
    x, ids = desk_features(config, source)
    rows = predict_desks(folder, seeds, x, ids)
    fixed = [r for r in rows if r["start"] == 0]
    print("Fixed angles")
    show_results(fixed, seeds)
    print("All twelve starting angles (including zero)")
    show_results(rows, seeds)
    save_or_check(folder / "desk_predictions.csv", rows, save)
    totals = []
    for mode, subset in [("fixed", fixed), ("rotated", rows)]:
        for desk in count_desks(subset):
            totals.append(dict(mode=mode, **desk))
    save_or_check(folder / "desk_totals.csv", totals, save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Training run in runs/")
    parser.add_argument("--save", action="store_true", help="Record results for a new run")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--make-pack", dest="source", action="store_const", const="make")
    group.add_argument("--from-pack", dest="source", action="store_const", const="pack")
    args = parser.parse_args()
    run(args.name, args.source, args.save)
