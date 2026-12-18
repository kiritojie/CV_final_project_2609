"""Train the classifier heads on frozen per-view features."""

import argparse
import csv
import json
from datetime import datetime
from hashlib import sha256
from time import perf_counter

import torch
from torch import nn

from features import get_split, load_features
from model import ViewClassifier, all_triples, predict_groups, save_torch, spaced_views
from prepare import ROOT


def random_views(x, count, rng):
    # 每个物体独立抽取 count 张，先产生随机顺序再截取，不会抽到同一个角度两次。
    order = torch.rand(len(x), 12, generator=rng).argsort(dim=1)
    indices = order[:, :count].to(x.device)
    objects = torch.arange(len(x), device=x.device).unsqueeze(1)
    return x[objects, indices]


def train_epoch(model, x, y, count, optimizer, batch_size, rng):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    order = torch.randperm(len(x), generator=rng).to(x.device)
    views = random_views(x, count, rng)
    for indices in order.split(batch_size):
        # 每次取一批物体。scores 的每一行有 10 个类别分数。
        scores = model(views[indices])
        loss = criterion(scores, y[indices])
        # 清掉上一批的梯度，再计算这一批的梯度，最后更新参数。
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(indices)
    return total_loss / len(x)


def run_one(method, seed, config, train, val, folder, writer):
    x, y, _ = train
    x_val, y_val, _ = val
    pooling = method.rstrip("0123456789")
    count = int(method[len(pooling):])
    run = f"{method}_s{seed}"
    groups = all_triples() if count == 3 else spaced_views(count)

    # 同一 seed 下分类头的初值、物体顺序和三视角采样都相同。
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = ViewClassifier(pooling).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])

    start = perf_counter()
    best = -1
    for epoch in range(1, config["epochs"] + 1):
        loss = train_epoch(model, x, y, count, optimizer, config["batch_size"], rng)
        model.eval()
        pred = predict_groups(model, x_val, groups)
        correct = (pred == y_val[:, None]).sum().item()
        accuracy = correct / pred.numel()
        writer.writerow([run, epoch, loss, accuracy, correct, pred.numel()])
        if correct > best:
            best = correct
            best_epoch = epoch
            save_torch({"run": run, "epoch": epoch, "pooling": pooling, "views": count,
                        "weights": model.state_dict()}, folder / (run + ".pt"))
    print(f"{run}  epoch {best_epoch}  val {best/pred.numel():.2%}  "
          f"{perf_counter()-start:.1f}s", flush=True)


def train_all(name=None, quick=False):
    config = json.loads((ROOT / "experiment.json").read_text())
    if quick:
        config.update(seeds=[17], models=["max1", "max3"], epochs=3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_features()
    for field in ["split_seed", "silhouette_iou"]:
        if config[field] != data[field]:
            raise ValueError(f"{field} changed. Run prepare.py and features.py again.")
    train = get_split(data, "train", device)
    val = get_split(data, "val", device)
    print(f"Train {len(train[1])}, validation {len(val[1])}, device {device}")
    if not name:
        name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    folder = ROOT / "runs" / name
    if folder.exists():
        raise FileExistsError(f"Run {name} already exists. Choose a new --name.")
    folder.mkdir(parents=True, exist_ok=False)
    print("Saving to", name, flush=True)
    config["device"] = device
    config["encoder"] = data["encoder"]
    config["split_sha256"] = data["split_sha256"]
    config["run_ids"] = [f"{method}_s{seed}" for method in config["models"] for seed in config["seeds"]]
    config["training_code"] = {p: sha256((ROOT / p).read_text(encoding="utf-8").encode()).hexdigest()
                               for p in ["prepare.py", "split_groups.py", "render.py", "features.py",
                                         "model.py", "train.py"]}
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    with (folder / "history.csv").open("x", newline="", buffering=1) as log:
        writer = csv.writer(log)
        writer.writerow(["run", "epoch", "train_loss", "val_accuracy", "correct", "total"])
        for method in config["models"]:
            for seed in config["seeds"]:
                run_one(method, seed, config, train, val, folder, writer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", help="New folder inside runs/ (default uses the current time)")
    parser.add_argument("--quick", action="store_true", help="Two short practice runs")
    args = parser.parse_args()
    train_all(args.name, args.quick)
