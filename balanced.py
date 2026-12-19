"""只改变三张图如何组合。每个物体在 36 轮内的每张图都用 9 次。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from desk_angles import ANGLES
from features import get_split, load_features
from model import ViewClassifier, load_head, predict_groups, save_torch
from practice import make_layouts
from prepare import CLASSES, ROOT, read_split


def schedule(n, seed):
    # 每一列代表一件物体。每个物体每 12 轮走完全部起点。
    rng = torch.Generator().manual_seed(seed)
    blocks = []
    for _ in range(3):
        first = torch.rand(n, 12, generator=rng).argsort(dim=1)
        blocks.append(first.T)
    starts = torch.cat(blocks)
    orders = torch.stack([torch.randperm(n, generator=rng) for _ in range(36)])
    return starts, orders


def camera_indices(starts, angles):
    # 起点 330° 加 60° 会绕回到 30°，对应下标 1。
    layouts = torch.tensor(make_layouts(angles))
    return layouts[starts]


def fit(model, x, y, cameras, orders, config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    losses = []
    model.train()
    for views, order in zip(cameras, orders):
        total = 0.0
        for batch in order.split(config["batch_size"]):
            # x[物体编号, 视角编号] 取出这一批物体各自的三张图。
            inputs = x[batch[:, None], views[batch]]
            loss = criterion(model(inputs), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(y))
    return losses


def validate(folder, run, x, y):
    # 统一使用第 36 轮，验证结果不参与选轮次。
    model = load_head(folder / (run + ".pt"), x.device)
    predictions = []
    for layout, angles in ANGLES.items():
        pred = predict_groups(model, x, make_layouts(angles))
        accuracy = (pred == y[:, None]).float().mean().item()
        print(f"  {layout} {accuracy:.2%}", end="")
        predictions.append(pred.cpu().numpy())
    print(flush=True)
    return predictions


def run_study(name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Use a single new folder name under runs/")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_features()
    settings = json.loads((ROOT / "experiment.json").read_text())
    config = {k: settings[k] for k in ["seeds", "batch_size", "learning_rate", "weight_decay"]}
    sources = ["balanced.py", "model.py", "features.py", "prepare.py", "practice.py", "desk_angles.py"]
    config.update(layouts=ANGLES, epochs=36, blocks=3, views_per_epoch=3, selection="last",
                  encoder=data["encoder"], split_sha256=data["split_sha256"], device=device,
                  sources={s: hashlib.sha256((ROOT / s).read_text(encoding="utf-8").encode()).hexdigest()
                           for s in sources})
    train_x, train_y, train_ids = get_split(data, "train", device)
    val_x, val_y, val_ids = get_split(data, "val", device)
    for split, ids, labels in [("train", train_ids, train_y), ("val", val_ids, val_y)]:
        rows = [r for r in read_split() if r["split"] == split]
        if ids != [r["id"] for r in rows] or [CLASSES[i] for i in labels.tolist()] != [r["label"] for r in rows]:
            raise ValueError("Feature IDs or labels do not match the split")
    print(f"{len(train_ids)} train, {len(val_ids)} validation, {device}")
    folder = ROOT / "runs" / name
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "config.json").open("x", newline="", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    predictions = []
    with (folder / "history.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["run", "epoch", "train_loss"])
        for seed in config["seeds"]:
            starts, orders = schedule(len(train_ids), seed)
            by_seed = []
            for layout, angles in ANGLES.items():
                run = f"{layout}_s{seed}"
                torch.manual_seed(seed)
                model = ViewClassifier("max").to(device)
                cameras = camera_indices(starts, angles)
                losses = fit(model, train_x, train_y, cameras.to(device), orders.to(device), config)
                for epoch, loss in enumerate(losses, 1):
                    writer.writerow([run, epoch, loss])
                f.flush()
                save_torch(dict(run=run, epoch=len(losses), pooling="max", views=3,
                                weights=model.state_dict()), folder / (run + ".pt"))
                print(f"{run}  loss {losses[0]:.4f} -> {losses[-1]:.4f}", end="")
                by_seed.append(validate(folder, run, val_x, val_y))
            predictions.append(by_seed)
    # 数组顺序为种子、训练布局、验证布局、物体、起点。
    np.savez_compressed(folder / "validation.npz", ids=val_ids, labels=val_y.cpu().numpy(),
                        seeds=config["seeds"], layouts=list(ANGLES),
                        predictions=np.array(predictions, dtype=np.uint8))
    print("Saved", folder.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    run_study(parser.parse_args().name)
