"""Recount the crossed experiment. A complete image cache is optional."""

import argparse
import csv
import hashlib
import json

import numpy as np
import torch

from balanced import ANGLES, ROOT, camera_indices, schedule
from desk_angles import desk_features
from features import ENCODER, get_split, load_features
from model import load_head, predict_groups
from practice import make_layouts
from tools.run_names import MATCHED
from prepare import CACHE, CLASSES, read_split, split_digest


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(path, rows, save):
    if save and not path.exists():
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if read_csv(path) != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError(f"Check {path.name}")


def check_protocol(config):
    # 数据和日志齐全也可能拿错实验，先检查约定好的设置。
    expected = dict(seeds=[17, 42, 73], layouts=ANGLES, epochs=36, blocks=3, views_per_epoch=3,
                    selection="last", batch_size=128, learning_rate=0.001, weight_decay=0.01,
                    encoder=ENCODER)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Check the recorded training protocol: {key}")
    sources = ["balanced.py", "model.py", "features.py", "prepare.py", "practice.py", "desk_angles.py"]
    for file in sources:
        code = (ROOT / file).read_text(encoding="utf-8")
        if hashlib.sha256(code.encode()).hexdigest() != config["sources"].get(file):
            raise ValueError(f"Training source has changed: {file}")


def check_predictions(ids, labels, pred):
    if len(ids) != len(set(ids)) or labels.shape != (len(ids),) or pred.shape != (3, 3, 3, len(ids), 12):
        raise ValueError("Unexpected IDs or prediction shape")
    for numbers in (labels, pred):
        if numbers.dtype.kind not in "iu" or (numbers < 0).any() or (numbers >= len(CLASSES)).any():
            raise ValueError("A class index is outside the ten categories")
    for obj, label in zip(ids, labels):
        if obj.rsplit("_", 1)[0] != CLASSES[label]:
            raise ValueError(f"Check the label for {obj}")
    # 均匀布局每转 120° 只改变了三张图的顺序，最大池化结果应相同。
    np.testing.assert_array_equal(pred[:, :, 2, :, 4:], pred[:, :, 2, :, :-4])


def check_training(folder, settings, n):
    history = read_csv(folder / "history.csv")
    if len(history) != len(settings["seeds"]) * len(ANGLES) * 36:
        raise ValueError("Incorrect number of epoch records")
    index = []
    for seed in settings["seeds"]:
        starts, orders = schedule(n, seed)
        if not (orders.sort(1).values == torch.arange(n)).all():
            raise ValueError("A training object is missing or repeated")
        for layout, angles in ANGLES.items():
            cameras = camera_indices(starts, angles)
            # 逐物体清点，每 12 轮每张图应出现三次。
            for block in cameras.split(12):
                counts = torch.zeros(n, 12, dtype=torch.long)
                indices = block.transpose(0, 1).reshape(n, -1)
                counts.scatter_add_(1, indices, torch.ones_like(indices))
                if not (counts == 3).all():
                    raise ValueError("Unequal exposure")
            run = f"{layout}_s{seed}"
            rows = [r for r in history if r["run"] == run]
            if [int(r["epoch"]) for r in rows] != list(range(1, 37)):
                raise ValueError(f"Missing or repeated epoch for {run}")
            loss = np.array([float(r["train_loss"]) for r in rows])
            if not np.isfinite(loss).all() or (loss < 0).any():
                raise ValueError(f"Invalid training loss for {run}")
            path = folder / (run + ".pt")
            ckpt = torch.load(path, weights_only=True, map_location="cpu")
            if (ckpt["run"], ckpt["epoch"], ckpt["views"], ckpt["pooling"]) != (run, 36, 3, "max"):
                raise ValueError(f"Wrong checkpoint for {run}")
            if any(not torch.isfinite(w).all() for w in ckpt["weights"].values()):
                raise ValueError(f"Invalid weights for {run}")
            index.append(dict(run=run, epoch=36, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return index


def summarize(hit, desk, seeds):
    # hit 的形状是 [种子, 训练布局, 验证布局, 物体, 起点]。
    rows = []
    for label, mask in [("all", np.ones(len(desk), dtype=bool)), ("desk", desk)]:
        for i, train in enumerate(ANGLES):
            for j, view in enumerate(ANGLES):
                right = hit[:, i, j][:, mask, :]
                for s, seed in enumerate(seeds):
                    rows.append(dict(subset=label, train=train, view=view, seed=seed,
                                     correct=int(right[s].sum()), total=right[s].size,
                                     recall=f"{right[s].mean():.10f}"))
    return rows


def paired_totals(hit, desk, seed=460):
    result = []
    for name, mask in [("all", np.ones(len(desk), dtype=bool)), ("desk", desk)]:
        # 同一件物体的种子和起点一起取平均。单位为百分点。
        gap = hit[:, :, 2].astype(int) - hit[:, :, 0].astype(int)
        gap = 100 * gap[:, :, mask].mean(axis=3)
        rng = np.random.default_rng(seed)
        draw = rng.integers(0, mask.sum(), size=(5000, mask.sum()))
        for i, layout in enumerate([*ANGLES, "uniform_minus_adjacent_training"]):
            values = gap[:, i] if i < 3 else gap[:, 2] - gap[:, 0]
            by_object = values.mean(axis=0)
            lo, hi = np.percentile(by_object[draw].mean(axis=1), [2.5, 97.5])
            result.append(dict(subset=name, train=layout, objects=int(mask.sum()),
                               higher=int((by_object > 1e-9).sum()), equal=int((abs(by_object) <= 1e-9).sum()),
                               lower=int((by_object < -1e-9).sum()), mean_pp=f"{values.mean():.6f}",
                               low_pp=f"{lo:.6f}", high_pp=f"{hi:.6f}"))
    return result


def verify(name, source=None, save=False):
    torch.set_num_threads(2)
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    check_protocol(config)
    seeds = config["seeds"]
    with np.load(folder / "validation.npz") as data:
        ids, labels, pred = data["ids"], data["labels"], data["predictions"]
        np.testing.assert_array_equal(data["seeds"], seeds)
        np.testing.assert_array_equal(data["layouts"], list(ANGLES))
    check_predictions(ids, labels, pred)
    n = 3179
    if (CACHE / "split.csv").exists():
        if split_digest() != config["split_sha256"]:
            raise ValueError("Wrong data split")
        rows = list(read_split())
        n = sum(r["split"] == "train" for r in rows)
        val = [r for r in rows if r["split"] == "val"]
        np.testing.assert_array_equal(ids, [r["id"] for r in val])
        np.testing.assert_array_equal(labels, [CLASSES.index(r["label"]) for r in val])
        if len({r["group"] for r in val}) != len(val):
            raise ValueError("Bootstrap requires different validation groups")
    else:
        print("Public tables only. Rebuilding the schedule for the documented 3,179 objects.")
    desk = labels == CLASSES.index("desk")
    if len(ids) != 352 or desk.sum() != 19 or n != 3179:
        raise ValueError("Expected the recorded v2 split")
    if source:
        if source == "pack":
            x, names = desk_features(config, "pack")
            expected = pred[:, :, :, desk, :]
            np.testing.assert_array_equal(names, ids[desk])
        else:
            x, y, names = get_split(load_features(), "val", "cpu")
            expected = pred
            np.testing.assert_array_equal(names, ids)
            np.testing.assert_array_equal(y.numpy(), labels)
        for s, seed in enumerate(seeds):
            for i, layout in enumerate(ANGLES):
                model = load_head(folder / f"{layout}_s{seed}.pt")
                for j, angles in enumerate(ANGLES.values()):
                    got = predict_groups(model, x, make_layouts(angles))
                    np.testing.assert_array_equal(got.numpy(), expected[s, i, j])
        print(f"Replayed {expected.size} decisions on {len(x)} validation objects.")
    hit = pred == labels[None, None, None, :, None]
    table(folder / "checkpoints.csv", check_training(folder, config, n), save)
    table(folder / "scores.csv", summarize(hit, desk, seeds), save)
    table(folder / "paired.csv", paired_totals(hit, desk), save)
    print(f"Verified {pred.size} validation decisions, 9 checkpoints and 9 exposures per training image.")
    print("Training rows and validation columns", list(ANGLES))
    print("Accuracy (%)\n", np.round(hit.mean((0, 3, 4)) * 100, 2))
    print("Desk recall (%)\n", np.round(hit[:, :, :, desk].mean((0, 3, 4)) * 100, 2))
    # 总次数相同的两组，认对的不一定是同一批。
    desk_hits = hit[:, :, :, desk, :]
    change = desk_hits[:, 1, 1].astype(int) - desk_hits[:, 1, 2].astype(int)
    by_desk = change.sum(axis=(0, 2))
    print("Opposite training, opposite vs uniform on desks",
          "| gained", int((change > 0).sum()), "lost", int((change < 0).sum()),
          "| more, equal, fewer", int((by_desk > 0).sum()), int((by_desk == 0).sum()),
          int((by_desk < 0).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=MATCHED)
    parser.add_argument("--save", action="store_true", help="Create new result tables")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--from-cache", dest="source", action="store_const", const="cache")
    inputs.add_argument("--from-pack", dest="source", action="store_const", const="pack")
    args = parser.parse_args()
    verify(args.name, args.source, args.save)
