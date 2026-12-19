"""练习用。在 CPU 上观察 max3_s17 的第一批数据，只更新一次，不保存权重。"""

import argparse
import json

import torch
from torch import nn

from features import get_split, load_features
from model import ViewClassifier, save_torch
from prepare import CLASSES, ROOT, read_split, split_digest
from train import random_views


PACK = ROOT / "samples" / "first_batch.pt"


def first_batch(size, source):
    rows = [r for r in read_split() if r["split"] == "train"]
    # 与训练循环使用相同的随机数。先打乱物体，再给每件物体抽三个角度。
    rng = torch.Generator().manual_seed(17)
    batch = torch.randperm(len(rows), generator=rng)[:size]
    ids = [rows[i]["id"] for i in batch]
    labels = torch.tensor([CLASSES.index(rows[i]["label"]) for i in batch])
    angles = random_views(torch.arange(12).expand(len(rows), 12), 3, rng)[batch]
    if source == "pack":
        data = torch.load(PACK, map_location="cpu", weights_only=True)
        if (data["split_sha256"] != split_digest() or data["ids"] != ids or
                not torch.equal(data["angles"], angles) or not torch.equal(data["labels"], labels)):
            raise ValueError("The saved batch differs from the training split or camera draws")
        views = data["views"]
    else:
        x, y, names = get_split(load_features(), "train", "cpu")
        if [names[i] for i in batch] != ids or not torch.equal(y[batch], labels):
            raise ValueError("Check feature order against the training split")
        views = x[batch[:, None], angles]
        if source == "make":
            save_torch(dict(views=views, labels=labels, ids=ids, angles=angles,
                            split_sha256=split_digest()), PACK)
    if views.shape != (len(ids), 3, 512) or not torch.isfinite(views).all():
        raise ValueError("Expected three finite 512-dimensional vectors for each object")
    print("First training ID", ids[0], "angles in degrees", (angles[0] * 30).tolist())
    return views, labels


def main(source=None):
    torch.set_num_threads(2)
    config = json.loads((ROOT / "experiment.json").read_text())
    views, labels = first_batch(config["batch_size"], source)
    torch.manual_seed(17)
    model = ViewClassifier("max")
    print("View features", list(views.shape))
    print("After max pooling", list(views.max(dim=1).values.shape))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    scores = model(views)
    loss = criterion(scores, labels)
    print("Class scores", list(scores.shape))
    print("Loss before update", loss.item())

    # 在 PyCharm 里给下面三行打断点，查看同一个权重和它的梯度。
    weight = model.classifier[1].weight
    optimizer.zero_grad()
    print("Weight before update", weight[0, 0].item())
    loss.backward()
    print("Gradient", weight.grad[0, 0].item())
    optimizer.step()
    print("Weight after update", weight[0, 0].item())

    # 再算一次相同样本的损失。这只能说明这批训练样本上的变化。
    with torch.no_grad():
        new_loss = criterion(model(views), labels)
        print("Loss on the same batch after update", new_loss.item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--make-pack", dest="source", action="store_const", const="make")
    group.add_argument("--from-pack", dest="source", action="store_const", const="pack")
    main(parser.parse_args().source)
